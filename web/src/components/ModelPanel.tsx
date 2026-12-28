import { engine, type EngineStatus } from "../state/engine";
import { Logo } from "./Icons";

const gb = (b: number) => (b / 1e9).toFixed(2);

/** Shown until the model is ready: what will happen, a progress bar, or why it can't run here. */
export function ModelPanel({ status }: { status: EngineStatus }) {
  return (
    <div className="model-panel">
      <Logo size={40} />
      <h1>ashLM</h1>
      <p className="lede">A 1.7B-parameter language model trained from scratch, running entirely on your GPU.
        Nothing you type leaves this device.</p>
      {status.kind === "idle" && (
        <>
          <button className="primary" onClick={() => engine.load()}>Load the model</button>
          <p className="fine">Downloads 3.4 GB of weights once, from Hugging Face; after that it loads from this
            device. Needs a desktop browser with WebGPU (recent Chrome, Edge or Safari) and about 4 GB of free memory.</p>
        </>
      )}
      {status.kind === "loading" && (
        <div className="progress-block">
          <div className="progress"><div style={{ width: `${(100 * status.loaded) / Math.max(1, status.total)}%` }} /></div>
          <p className="fine">
            {status.stage === "gpu" ? "Moving the weights to the GPU…"
              : status.total === 0 ? "Connecting…"
              : status.fromCache && status.fromCache === status.loaded ? `Loading from this device: ${gb(status.loaded)} of ${gb(status.total)} GB`
              : `Downloading ${gb(status.loaded)} of ${gb(status.total)} GB`}
          </p>
        </div>
      )}
      {status.kind === "unsupported" && (
        <p className="warn">{status.reason} ashLM needs WebGPU: try a recent version of Chrome, Edge or Safari on a computer.</p>
      )}
      {status.kind === "error" && (
        <>
          <p className="warn">Loading failed: {status.message}</p>
          <button className="primary" onClick={() => { engine.status = { kind: "idle" }; engine.load(); }}>Try again</button>
        </>
      )}
    </div>
  );
}
