import {Chessboard, COLOR, INPUT_EVENT_TYPE} from "./vendor/cm-chessboard/src/Chessboard.js"
import {Markers, MARKER_TYPE} from "./vendor/cm-chessboard/src/extensions/markers/Markers.js"
import {Arrows, ARROW_TYPE} from "./vendor/cm-chessboard/src/extensions/arrows/Arrows.js"
import {PromotionDialog, PROMOTION_DIALOG_RESULT_TYPE} from "./vendor/cm-chessboard/src/extensions/promotion-dialog/PromotionDialog.js"
import {Chess} from "./vendor/chess.js/chess.js"

const $ = (id) => document.getElementById(id)

// ===========================================================================
// Engine: talks UCI to the WebAssembly engine running in a Web Worker.
// The worker handles one command at a time, so searches form a queue; a
// cancelled search still runs to completion, but its output is ignored.
// ===========================================================================
class Engine {
    constructor() {
        this.worker = new Worker("engine-worker.js")
        this.jobs = []
        this.ready = new Promise((resolve) => (this.markReady = resolve))
        this.worker.onmessage = (e) => this.onMessage(e.data)
    }

    onMessage(msg) {
        if (msg.type === "ready") return this.markReady()
        const line = msg.line
        const job = this.jobs[0]
        if (!job) return
        if (line.startsWith("info depth")) {
            if (!job.cancelled && job.onInfo) job.onInfo(parseInfo(line))
        } else if (line.startsWith("bestmove")) {
            this.jobs.shift()
            job.resolve(job.cancelled ? null : line.split(" ")[1])
        }
    }

    // Returns {promise -> best move in UCI notation (null if cancelled), cancel()}
    search(fen, goArgs, onInfo) {
        const job = {onInfo, cancelled: false}
        const promise = new Promise((resolve) => (job.resolve = resolve))
        this.jobs.push(job)
        this.worker.postMessage(`position fen ${fen}`)
        this.worker.postMessage(`go ${goArgs}`)
        return {promise, cancel: () => (job.cancelled = true)}
    }

    get busy() { return this.jobs.length > 0 }

    newGame() { this.worker.postMessage("ucinewgame") }
}

function parseInfo(line) {
    const t = line.split(" ")
    const info = {pv: []}
    for (let i = 0; i < t.length; i++) {
        switch (t[i]) {
            case "depth": info.depth = +t[++i]; break
            case "nodes": info.nodes = +t[++i]; break
            case "time": info.time = +t[++i]; break
            case "score": info.kind = t[++i]; info.value = +t[++i]; break   // "cp" or "mate"
            case "pv": info.pv = t.slice(i + 1); i = t.length; break
        }
    }
    return info
}

// ===========================================================================
// State
// ===========================================================================
const engine = new Engine()
const chess = new Chess()
let mode = "play"            // "play" | "analyse"
let userColor = "w"
let colorChoice = "w"
let job = null               // current engine search (play move or analysis)
let thinking = false         // engine is choosing a move in play mode
let pendingPromotion = false
let lastInfo = null          // latest analysis info for the current position
let lastInfoFen = null
let gameStartFen = chess.fen() // position the move list counts from (start or loaded FEN)

// Clocks (play mode). tcMinutes 0 = Classical: no clock, engine thinks up to 7 s.
const CLASSICAL_MOVETIME = 7000
let tcMinutes = 5
const clock = {w: 0, b: 0}    // remaining ms, as of clockSince
let clockRunning = null       // "w" | "b" | null
let clockSince = 0
let flagged = null            // colour that ran out of time

const board = new Chessboard($("board"), {
    position: chess.fen(),
    assetsUrl: "vendor/cm-chessboard/assets/",
    style: {cssClass: "default", showCoordinates: true, pieces: {file: "pieces/standard.svg"}, animationDuration: 200},
    extensions: [{class: Markers, props: {autoMarkers: MARKER_TYPE.frame}}, {class: Arrows}, {class: PromotionDialog}]
})

// ===========================================================================
// Board input
// ===========================================================================
function isOver() { return chess.isGameOver() || flagged !== null }

function canUserMove() {
    if (isOver() || pendingPromotion) return false
    if (mode === "play") return !thinking && chess.turn() === userColor
    return true
}

board.enableMoveInput((event) => {
    switch (event.type) {
        case INPUT_EVENT_TYPE.moveInputStarted: {
            if (!canUserMove()) return false
            const moves = chess.moves({square: event.squareFrom, verbose: true})
            board.removeLegalMovesMarkers()
            board.addLegalMovesMarkers(moves)
            return moves.length > 0
        }
        case INPUT_EVENT_TYPE.validateMoveInput: {
            board.removeLegalMovesMarkers()
            const candidates = chess.moves({square: event.squareFrom, verbose: true})
                .filter((m) => m.to === event.squareTo)
            if (candidates.length === 0) return false
            if (candidates[0].promotion) {
                pendingPromotion = true
                const color = chess.turn() === "w" ? COLOR.white : COLOR.black
                board.showPromotionDialog(event.squareTo, color, (result) => {
                    pendingPromotion = false
                    if (result.type === PROMOTION_DIALOG_RESULT_TYPE.pieceSelected) {
                        playMove({from: event.squareFrom, to: event.squareTo, promotion: result.piece.charAt(1)})
                        syncBoard(false)
                    } else {
                        syncBoard(false)
                    }
                })
                return true
            }
            playMove({from: event.squareFrom, to: event.squareTo}, {fromBoard: true})
            return true
        }
        case INPUT_EVENT_TYPE.moveInputCanceled:
            board.removeLegalMovesMarkers()
            break
        case INPUT_EVENT_TYPE.moveInputFinished:
            if (!pendingPromotion) syncBoard(true)   // fixes castling / en passant / promotion visuals
            break
    }
})

// ===========================================================================
// Game flow
// ===========================================================================
// fromBoard: the user just dragged/clicked this move, and the board is still
// animating it -- moveInputFinished re-syncs the board afterwards.
function playMove(move, {fromBoard = false, byEngine = false} = {}) {
    if (isOver()) return false
    let played
    chargeClock()   // the mover's thinking time comes off their clock
    try { played = chess.move(move) } catch { return false }
    if (!played) return false
    afterPositionChange({sync: !fromBoard, keepEval: byEngine})
    return true
}

function afterPositionChange({sync = true, keepEval = false} = {}) {
    cancelSearch()
    if (sync) syncBoard(true)
    renderMoves()
    updateStatus()
    if (!keepEval) clearEngineOutput()   // after the engine's own move, keep showing its evaluation
    updateClockState()
    renderClocks()
    if (isOver()) return
    if (mode === "play" && chess.turn() !== userColor) engineMove()
    if (mode === "analyse") startAnalysis()
}

function cancelSearch() {
    if (job) job.cancel()
    job = null
    thinking = false
    document.body.classList.remove("thinking")
    board.removeArrows()
}

function engineMove() {
    const fen = chess.fen()
    thinking = true
    document.body.classList.add("thinking")
    updateStatus()
    job = engine.search(fen, playGoArgs(), (info) => showInfo(info, fen))
    const mine = job
    mine.promise.then((best) => {
        if (job !== mine || !best || chess.fen() !== fen) return
        job = null
        thinking = false
        document.body.classList.remove("thinking")
        playMove(uciToMove(best), {byEngine: true})
    })
}

// Analysis: iterative deepening across separate "go depth N" searches, so a
// position change is picked up within one depth instead of a whole search.
function startAnalysis() {
    const fen = chess.fen()
    const budget = +$("analyseTime").value
    const started = performance.now()
    document.body.classList.add("thinking")
    let depth = 1
    const next = () => {
        job = engine.search(fen, `depth ${depth}`, (info) => showInfo(info, fen))
        const mine = job
        mine.promise.then((best) => {
            if (job !== mine || !best || chess.fen() !== fen) return
            const mate = lastInfo && lastInfoFen === fen && lastInfo.kind === "mate"
            if (performance.now() - started < budget && depth < 64 && !mate) {
                depth++
                next()
            } else {
                job = null
                document.body.classList.remove("thinking")
            }
        })
    }
    next()
}

// "go" arguments for the engine's move: the real clock in timed games (the
// engine does its own time management), 7 s per move in Classical, plus the
// difficulty's depth cap.
function playGoArgs() {
    let args = tcMinutes > 0
        ? `wtime ${Math.max(1, Math.round(remaining("w")))} btime ${Math.max(1, Math.round(remaining("b")))} winc 0 binc 0`
        : `movetime ${CLASSICAL_MOVETIME}`
    const depth = +$("level").value
    if (depth > 0) args += ` depth ${depth}`
    return args
}

// ===========================================================================
// Clocks
// ===========================================================================
function remaining(color) {
    return clock[color] - (clockRunning === color ? performance.now() - clockSince : 0)
}

function chargeClock() {
    if (!clockRunning) return
    const now = performance.now()
    clock[clockRunning] -= now - clockSince
    clockSince = now
}

function resetClocks() {
    clock.w = clock.b = tcMinutes * 60000
    clockRunning = null
    flagged = null
}

// After any position change: run the side to move's clock, but only in a
// timed play-mode game that has started (after White's first move) and isn't over.
function updateClockState() {
    chargeClock()
    const live = mode === "play" && tcMinutes > 0 && !isOver() && chess.history().length > 0
    clockRunning = live ? chess.turn() : null
    clockSince = performance.now()
}

function formatClock(ms) {
    ms = Math.max(0, ms)
    const total = ms / 1000
    const m = Math.floor(total / 60)
    if (ms < 10000) return `0:0${Math.floor(total)}.${Math.floor((ms % 1000) / 100)}`
    const sec = Math.floor(total % 60)
    return `${m}:${String(sec).padStart(2, "0")}`
}

function renderClocks() {
    const bottom = board.getOrientation() === COLOR.white ? "w" : "b"
    const top = bottom === "w" ? "b" : "w"
    for (const [id, color] of [["clockBottom", bottom], ["clockTop", top]]) {
        const row = $(id)
        const name = mode === "play"
            ? (color === userColor ? "You" : "Deep Chess") + (color === "w" ? " (White)" : " (Black)")
            : (color === "w" ? "White" : "Black")
        row.querySelector(".clock-name").textContent = name
        const timed = mode === "play" && tcMinutes > 0
        const left = remaining(color)
        row.querySelector(".clock-time").textContent = timed ? formatClock(left) : (mode === "play" ? "∞" : "")
        row.querySelector(".clock-time").style.display = timed || mode === "play" ? "" : "none"
        row.classList.toggle("active", clockRunning === color)
        row.classList.toggle("low", timed && left < 10000 && (clockRunning === color || flagged === color))
    }
}

function onFlag(color) {
    chargeClock()
    clock[color] = 0
    flagged = color
    clockRunning = null
    cancelSearch()
    board.removeLegalMovesMarkers()
    updateStatus()
    renderClocks()
}

setInterval(() => {
    if (clockRunning) {
        if (remaining(clockRunning) <= 0) onFlag(clockRunning)
        renderClocks()
    }
}, 100)

function uciToMove(uci) {
    return {from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci.length > 4 ? uci[4] : undefined}
}

// ===========================================================================
// Display
// ===========================================================================
function syncBoard(animated) {
    board.setPosition(chess.fen(), animated)
    board.removeMarkers(MARKER_TYPE.square)
    board.removeMarkers(MARKER_TYPE.circleDanger)
    const hist = chess.history({verbose: true})
    const last = hist[hist.length - 1]
    if (last) {
        board.addMarker(MARKER_TYPE.square, last.from)
        board.addMarker(MARKER_TYPE.square, last.to)
    }
    if (chess.inCheck()) {
        for (const row of chess.board()) for (const p of row)
            if (p && p.type === "k" && p.color === chess.turn()) board.addMarker(MARKER_TYPE.circleDanger, p.square)
    }
    $("fen").value = chess.fen()
}

function updateStatus() {
    const el = $("status")
    el.classList.remove("over")
    const side = chess.turn() === "w" ? "White" : "Black"
    let text
    if (flagged) {
        const winner = flagged === "w" ? "Black" : "White"
        text = `${flagged === "w" ? "White" : "Black"} ran out of time — ${winner} wins`
        if (mode === "play") text += flagged === userColor ? ". Deep Chess wins!" : ". You win!"
    } else if (chess.isCheckmate()) {
        text = `Checkmate — ${chess.turn() === "w" ? "Black" : "White"} wins`
        if (mode === "play") text += chess.turn() === userColor ? ". Deep Chess wins!" : ". You win!"
    } else if (chess.isStalemate()) text = "Draw by stalemate"
    else if (chess.isThreefoldRepetition()) text = "Draw by threefold repetition"
    else if (chess.isInsufficientMaterial()) text = "Draw — insufficient material"
    else if (chess.isDraw()) text = "Draw by the fifty-move rule"
    else if (mode === "play") text = thinking ? "Deep Chess is thinking…" : "Your move" + (chess.inCheck() ? " — you're in check" : "")
    else text = `${side} to move` + (chess.inCheck() ? " — check" : "")
    if (isOver()) el.classList.add("over")
    el.textContent = text
}

function resetEvalBar() {
    $("evalFill").style.height = "50%"
    $("evalLabel").textContent = "0.0"
    $("evalBar").classList.remove("black-better")
}

function clearEngineOutput() {
    $("engineEval").textContent = "—"
    $("enginePv").textContent = ""
    $("engineStats").textContent = "—"
}

function formatScore(info, whiteToMove) {
    // engine scores are from the side to move's point of view; show White's
    const sign = whiteToMove ? 1 : -1
    if (info.kind === "mate") {
        const m = info.value * sign
        return {text: m > 0 ? `M${m}` : `-M${-m}`, white: m > 0 ? 1 : 0}
    }
    const cp = info.value * sign
    const white = 1 / (1 + Math.exp(-0.00368208 * cp))   // lichess-style win chance
    return {text: (cp >= 0 ? "+" : "") + (cp / 100).toFixed(2), white}
}

function showInfo(info, fen) {
    if (fen !== chess.fen()) return
    lastInfo = info
    lastInfoFen = fen
    const nps = info.time > 0 ? Math.round(info.nodes / info.time * 1000) : 0

    // In a game, only show how hard the engine is thinking -- never its
    // evaluation or its planned moves, which would give the game away.
    if (mode === "play") {
        $("engineEval").textContent = `Depth ${info.depth}`
        $("engineStats").textContent = info.time >= 20 ? `${formatCount(nps)} positions/s` : ""
        $("enginePv").textContent = `${formatCount(info.nodes)} positions searched`
        return
    }
    const whiteToMove = fen.split(" ")[1] === "w"
    const score = formatScore(info, whiteToMove)

    $("engineEval").textContent = score.text
    $("engineStats").textContent = `depth ${info.depth} · ${formatCount(info.nodes)} nodes` + (info.time >= 20 ? ` · ${formatCount(nps)}/s` : "")
    $("enginePv").textContent = pvToSan(fen, info.pv.slice(0, 12))

    const pct = Math.min(98, Math.max(2, score.white * 100))
    $("evalFill").style.height = pct + "%"
    $("evalLabel").textContent = score.text.replace("+", "")
    $("evalBar").classList.toggle("black-better", score.white < 0.5)

    if (mode === "analyse" && info.pv[0]) {
        board.removeArrows()
        board.addArrow(ARROW_TYPE.success, info.pv[0].slice(0, 2), info.pv[0].slice(2, 4))
    }
}

function formatCount(n) {
    if (n >= 1e6) return (n / 1e6).toFixed(1) + "M"
    if (n >= 1e3) return (n / 1e3).toFixed(0) + "k"
    return String(n)
}

function pvToSan(fen, pv) {
    const c = new Chess(fen)
    const out = []
    for (const uci of pv) {
        let m
        try { m = c.move(uciToMove(uci)) } catch { break }
        if (!m) break
        const num = c.turn() === "b" ? `${c.moveNumber()}. ` : (out.length === 0 ? `${c.moveNumber() - 1}… ` : "")
        out.push(num + m.san)
    }
    return out.join(" ")
}

function renderMoves() {
    const list = $("moves")
    list.innerHTML = ""
    const hist = chess.history()
    const startBlack = gameStartFen.split(" ")[1] === "b"
    let li = null
    hist.forEach((san, i) => {
        const plyIndex = i + (startBlack ? 1 : 0)
        if (plyIndex % 2 === 0 || !li) {
            li = document.createElement("li")
            if (startBlack && i === 0) {
                const dots = document.createElement("span")
                dots.className = "ply"
                dots.textContent = "…"
                li.appendChild(dots)
            }
            list.appendChild(li)
        }
        const span = document.createElement("span")
        span.className = "ply" + (i === hist.length - 1 ? " last" : "")
        span.textContent = san
        li.appendChild(span)
    })
    list.scrollTop = list.scrollHeight
}

// ===========================================================================
// Controls
// ===========================================================================
function setMode(newMode) {
    mode = newMode
    document.body.classList.toggle("play-mode", mode === "play")
    resetEvalBar()
    $("tabPlay").classList.toggle("active", mode === "play")
    $("tabAnalyse").classList.toggle("active", mode === "analyse")
    $("tabPlay").setAttribute("aria-selected", mode === "play")
    $("tabAnalyse").setAttribute("aria-selected", mode === "analyse")
    $("playBody").classList.toggle("hidden", mode !== "play")
    $("analyseBody").classList.toggle("hidden", mode !== "analyse")
    updateTakeBack()
    afterPositionChange()
}

function newGame() {
    cancelSearch()
    engine.newGame()
    chess.reset()
    gameStartFen = chess.fen()
    resetClocks()
    userColor = colorChoice === "r" ? (Math.random() < 0.5 ? "w" : "b") : colorChoice
    setOrientation(userColor === "w" ? COLOR.white : COLOR.black)
    afterPositionChange()
}

function setOrientation(color) {
    board.setOrientation(color)
    $("evalBar").classList.toggle("flipped", color === COLOR.black)
    renderClocks()
}

function flip() {
    setOrientation(board.getOrientation() === COLOR.white ? COLOR.black : COLOR.white)
}

// Take-backs are only allowed when there's no clock (Classical, or analysis).
function updateTakeBack() {
    const timed = tcMinutes > 0
    $("undo").disabled = timed
    $("undo").title = timed ? "Take-backs are only available in Classical (untimed) games" : ""
}

function takeBack() {
    if (chess.history().length === 0) return
    if (mode === "play" && tcMinutes > 0) return
    flagged = null
    const wasThinking = thinking
    cancelSearch()
    chess.undo()
    // in play mode, step back to a position where it's the player's move
    if (mode === "play" && !wasThinking && chess.turn() !== userColor && chess.history().length > 0) chess.undo()
    afterPositionChange()
}

$("tabPlay").onclick = () => setMode("play")
$("tabAnalyse").onclick = () => setMode("analyse")
$("newGame").onclick = newGame
$("undo").onclick = takeBack
$("undoA").onclick = takeBack
$("flip").onclick = flip
$("flipA").onclick = flip
$("resetA").onclick = () => { cancelSearch(); chess.reset(); gameStartFen = chess.fen(); afterPositionChange() }
$("playBest").onclick = () => {
    if (lastInfo && lastInfoFen === chess.fen() && lastInfo.pv[0]) playMove(uciToMove(lastInfo.pv[0]))
}
$("analyseTime").onchange = () => { if (mode === "analyse") afterPositionChange() }

for (const btn of $("tcGrid").querySelectorAll("button")) {
    btn.onclick = () => {
        tcMinutes = +btn.dataset.min
        for (const b of $("tcGrid").querySelectorAll("button")) b.classList.toggle("active", b === btn)
        $("tcNote").textContent = tcMinutes > 0
            ? "No increment. The clock starts after White's first move."
            : "No clock — take your time. Deep Chess thinks for up to 7 seconds per move."
        updateTakeBack()
        newGame()
    }
}

for (const btn of $("colorSeg").querySelectorAll("button")) {
    btn.onclick = () => {
        colorChoice = btn.dataset.color
        for (const b of $("colorSeg").querySelectorAll("button")) b.classList.toggle("active", b === btn)
        newGame()
    }
}

$("loadFen").onclick = () => {
    const fen = $("fen").value.trim()
    const msg = $("fenMsg")
    try {
        cancelSearch()
        chess.load(fen)
        gameStartFen = chess.fen()
        resetClocks()
        msg.textContent = "Position loaded."
        msg.classList.remove("error")
        if (mode === "play") userColor = chess.turn()
        afterPositionChange()
    } catch (e) {
        msg.textContent = "Invalid FEN: " + (e.message || e)
        msg.classList.add("error")
    }
}
$("copyFen").onclick = () => copy(chess.fen(), "FEN copied.")
$("copyPgn").onclick = () => copy(chess.pgn(), "PGN copied.")

function copy(text, done) {
    const msg = $("fenMsg")
    navigator.clipboard.writeText(text).then(
        () => { msg.textContent = done; msg.classList.remove("error") },
        () => { msg.textContent = "Couldn't access the clipboard."; msg.classList.add("error") })
}

// keep the eval bar exactly as tall as the board
new ResizeObserver(() => { $("evalBar").style.height = $("board").clientHeight + "px" }).observe($("board"))

// ===========================================================================
// Start
// ===========================================================================
$("fen").value = chess.fen()
document.body.classList.add("play-mode")
resetClocks()
updateTakeBack()
renderClocks()
engine.ready.then(() => {
    updateStatus()
    renderMoves()
})
