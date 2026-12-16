// `npm run dev` from the repo root: API (:8000, online trainer on) + website (:3000), both reachable
// from a phone on the same Wi-Fi. Ctrl+C stops both.
import { execSync, spawn } from "node:child_process";
import { networkInterfaces } from "node:os";

// Fail early and plainly if an earlier copy still holds a port.
for (const port of [3000, 8000]) {
  let pids = "";
  try {
    pids = execSync(`lsof -t -iTCP:${port} -sTCP:LISTEN`, { encoding: "utf8" }).trim();
  } catch {
    continue; // nothing listening (lsof exits 1)
  }
  console.error(
    `\n  Port ${port} is already in use (process ${pids.split("\n").join(", ")}).` +
      `\n  Another copy of Pulse Feed is probably running. Stop it with Ctrl+C in its terminal,` +
      `\n  or run:  kill ${pids.split("\n").join(" ")}\n`,
  );
  process.exit(1);
}

const lan =
  Object.values(networkInterfaces())
    .flat()
    .find((a) => a?.family === "IPv4" && !a.internal)?.address ?? "localhost";

const env = {
  ...process.env,
  PULSE_RUN_TRAINER: "true",
  PULSE_REPLAY_SPEED: "120", // background traffic, as in the hosted demo (Dockerfile)
  NEXT_PUBLIC_API_URL: `http://${lan}:8000`,
  PULSE_DEV_HOST: lan, // next.config.ts allows the phone to load dev assets from this address
};
const procs = [
  [
    "api",
    "uv",
    [
      "run",
      "uvicorn",
      "pulse.serving.app:app",
      "--host",
      "0.0.0.0",
      "--port",
      "8000",
    ],
    "backend",
  ],
  ["web", "pnpm", ["dev", "-H", "0.0.0.0", "-p", "3000"], "frontend"],
].map(([name, cmd, args, cwd]) => {
  const p = spawn(cmd, args, { cwd, env, stdio: ["ignore", "pipe", "pipe"] });
  const out = (d) =>
    process.stdout.write(d.toString().replace(/^(?=.)/gm, `[${name}] `));
  p.stdout.on("data", out);
  p.stderr.on("data", out);
  p.on("exit", (code) => {
    console.log(`[${name}] exited (${code}); stopping the other one`);
    stopAll(code ?? 1);
  });
  return p;
});

let stopping = false;
function stopAll(code) {
  if (stopping) return;
  stopping = true;
  for (const p of procs) p.kill("SIGINT");
  setTimeout(() => process.exit(code), 1500);
}
process.on("SIGINT", () => stopAll(0));

console.log(
  `\n  Pulse Feed\n  on this Mac:  http://localhost:3000\n  on a phone:   http://${lan}:3000  (same Wi-Fi)\n`,
);
