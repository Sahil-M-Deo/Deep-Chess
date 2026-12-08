// Runs the Deep Chess engine (engine.js + engine.wasm, built by web/build.sh)
// inside a Web Worker so searches never freeze the page.
//
// Main thread -> worker: a UCI command string, e.g. "position startpos moves e2e4"
// Worker -> main thread: {type: "ready"} once, then {type: "line", line} for
// every line the engine prints ("info depth ...", "bestmove ...", ...).
//
// Note: engine.js (Emscripten output) is loaded into this same global scope and
// defines globals of its own (e.g. `run`), so everything here is prefixed.

let deepChessReady = false
const deepChessPending = []

self.Module = {
    print: (line) => postMessage({type: "line", line}),
    printErr: (line) => postMessage({type: "line", line: "info string " + line}),
    postRun: [() => {
        deepChessReady = true
        postMessage({type: "ready"})
        while (deepChessPending.length) deepChessCommand(deepChessPending.shift())
    }]
}

importScripts("engine.js")

function deepChessCommand(cmd) {
    // Blocks until the command finishes (a "go" runs the whole search); the
    // info lines are posted to the page as they are printed.
    Module.ccall("uci_command", null, ["string"], [cmd])
}

onmessage = (e) => {
    if (deepChessReady) deepChessCommand(e.data)
    else deepChessPending.push(e.data)
}
