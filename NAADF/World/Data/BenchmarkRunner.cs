using ImGuiNET;
using Microsoft.Xna.Framework;
using NAADF.Common;
using NAADF.Gui;
using NAADF.World.Render;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

namespace NAADF.World.Data
{
    // How the sparse handler advances its ticks: its own real-time pacing, exactly one tick each frame, or not at all
    public enum FluidTickPacing { RealTime, OneTickPerFrame, Paused }

    /*
    * Runs scripted Sparse Eulerian benchmark scenarios in the basin: loads the empty world, builds the basin, places the fluid at fixed
    * coordinates, points the camera at the basin and measures every frame until the scenario's duration has passed. In real-time mode the
    * handler keeps its own pacing and the scenario clock is wall-clock time, in fixed-step mode the handler runs one tick per frame and the
    * clock is ticks times the tick length. At each capture point the simulation pauses, the image settles and a screenshot is saved; paused
    * frames are left out of every measurement. Writes the per-second CSV through FluidBenchmark and one summary line per run
    */
    public class BenchmarkRunner
    {
        public enum Scenario { Drop, Tap, DamBreak }
        public enum Mode { RealTime, FixedStep }

        private class ScenarioSetup
        {
            public float durationSeconds;
            public float[] captureSeconds;
        }

        private static readonly Dictionary<Scenario, ScenarioSetup> setups = new Dictionary<Scenario, ScenarioSetup>
        {
            { Scenario.Drop, new ScenarioSetup { durationSeconds = 12f, captureSeconds = new[] { 0.5f, 2f, 8f } } },
            { Scenario.Tap, new ScenarioSetup { durationSeconds = 30f, captureSeconds = new[] { 4f, 12f, 30f } } },
            { Scenario.DamBreak, new ScenarioSetup { durationSeconds = 10f, captureSeconds = new[] { 0.5f, 2f, 6f } } },
        };

        // Camera position and the point it looks at, relative to the basin's first interior cell: chosen so the fluid's origin and where it
        // ends up are in frame and not hidden by the basin walls, at the field of view below and a 2:1 window
        private static readonly Dictionary<Scenario, (Vector3, Vector3)> cameras = new Dictionary<Scenario, (Vector3, Vector3)>
        {
            { Scenario.Drop, (new Vector3(30, 65, 30), new Vector3(128, 28, 128)) },
            { Scenario.Tap, (new Vector3(60, 36, 65), new Vector3(128, 15, 26)) },
            { Scenario.DamBreak, (new Vector3(289, 143, 128), new Vector3(95, 7, 128)) },
        };
        private const float CameraFov = 50f;

        public const float TickSeconds = 0.016f;
        private const float TapSpeed = 25f;
        private const int WarmupFrames = 60;
        private const int SettleFrames = 60;
        private const int ResumeFrames = 3;
        private const int ShotTimeoutFrames = 120;

        private enum State { Idle, Warmup, Running, Capturing }

        public Scenario scenario = Scenario.Drop;
        public Mode mode = Mode.RealTime;
        public bool captureImages = true;

        private readonly Queue<(Scenario, Mode)> queue = new Queue<(Scenario, Mode)>();
        private bool startPending;
        private State state = State.Idle;
        private Scenario runScenario;
        private Mode runMode;
        private bool runCaptures;
        private string armName;
        private int stateFrames, nextCapture, resumeFrames;
        private bool waitingForShot;
        private string savedScreenshotPath;
        private bool savedScreenshotAtEnd;
        private long startTicks;
        private double clockMs;
        private string status = "Idle";
        private float? savedFov;

        private long frames;
        private double measuredMs, updateMs, updateMaxMs, uploadMs;
        private int peakSimulated;
        private readonly List<string> images = new List<string>();

        public bool Active => state != State.Idle;
        public bool Measuring { get; private set; }
        public string ArmName => armName;
        public string RunName => $"{runScenario.ToString().ToLowerInvariant()}_{(runMode == Mode.RealTime ? "realtime" : "fixedstep")}";

        private static SparseFluidHandler Handler => App.worldHandler.worldData.sparseFluidHandler;

        public void RenderImGui()
        {
            ImGui.Separator();
            ImGui.Text("Benchmark scenarios");
            if (Active)
            {
                ImGui.Text(status);
                if (ImGui.Button("Stop run"))
                {
                    queue.Clear();
                    Finish(false);
                }
                return;
            }

            ImGui.SetNextItemWidth(120);
            if (ImGui.BeginCombo("Scenario", scenario.ToString()))
            {
                foreach (Scenario s in Enum.GetValues(typeof(Scenario)))
                    if (ImGui.Selectable(s.ToString(), s == scenario))
                        scenario = s;
                ImGui.EndCombo();
            }
            ImGui.SameLine();
            ImGui.SetNextItemWidth(120);
            if (ImGui.BeginCombo("Pacing", mode.ToString()))
            {
                foreach (Mode m in Enum.GetValues(typeof(Mode)))
                    if (ImGui.Selectable(m.ToString(), m == mode))
                        mode = m;
                ImGui.EndCombo();
            }
            ImGuiCommon.HelperIcon("Drop: a 32^3 block falls 24 voxels into the basin. Tap: one 3x3 tap at 25 voxels/s fills the basin from one side. DamBreak: a 32 x 16 x 256 wall of water along one side of the basin is released. RealTime keeps the handler's own pacing and times the scenario in wall-clock seconds, so a slower arm gets less far; FixedStep runs exactly one tick per frame, so every arm simulates the same ticks. Each run loads the empty world and builds the basin first.", 500);
            ImGui.Checkbox("Capture images", ref captureImages);
            ImGuiCommon.HelperIcon("Pauses at three points of the scenario, lets the image settle and saves a screenshot to images/ next to the executable. Paused frames are left out of every measurement. The camera is placed for each scenario and the field of view is set to 50 degrees during runs; keep the window size the same across runs (the framing assumes a 2:1 window).", 500);

            if (ImGui.Button("Run"))
            {
                queue.Enqueue((scenario, mode));
                startPending = true;
            }
            ImGui.SameLine();
            if (ImGui.Button("Run all"))
            {
                foreach (Scenario s in Enum.GetValues(typeof(Scenario)))
                    foreach (Mode m in Enum.GetValues(typeof(Mode)))
                        queue.Enqueue((s, m));
                startPending = true;
            }
            ImGuiCommon.HelperIcon("Run all goes through every scenario in both pacings. Results: benchmarks/summary.csv (one line per run), benchmarks/<run>_<arm>_<time>.csv (one line per second), images/. Switch \"Lock to 60 fps\" off so the frame rate isn't capped.", 500);
            ImGui.Text(status);
        }

        // Called once per frame before the world update: starts queued runs, advances the scenario clock and drives the captures
        public void Update(float gameTime)
        {
            if (startPending && state == State.Idle)
            {
                startPending = false;
                StartNext();
                return;
            }
            if (state == State.Idle)
                return;

            SparseFluidHandler handler = Handler;
            stateFrames++;
            switch (state)
            {
                case State.Warmup:
                    handler.pacing = FluidTickPacing.Paused;
                    Measuring = false;
                    if (stateFrames >= WarmupFrames)
                        BeginMeasuring();
                    break;

                case State.Running:
                    long ticks = handler.ticks - startTicks;
                    double seconds = runMode == Mode.RealTime ? (clockMs + gameTime) / 1000.0 : ticks * (double)TickSeconds;
                    ScenarioSetup setup = setups[runScenario];
                    if (runCaptures && nextCapture < setup.captureSeconds.Length && seconds >= setup.captureSeconds[nextCapture] - 1e-6)
                    {
                        BeginCapture();
                        break;
                    }
                    if (seconds >= setup.durationSeconds - 1e-6)
                    {
                        Finish(true);
                        break;
                    }
                    if (runMode == Mode.RealTime)
                        clockMs += gameTime;
                    handler.pacing = runMode == Mode.RealTime ? FluidTickPacing.RealTime : FluidTickPacing.OneTickPerFrame;
                    Measuring = true;
                    status = $"{RunName} on {armName}: {seconds:F1} / {setup.durationSeconds:F0} s, tick {ticks}";
                    break;

                case State.Capturing:
                    handler.pacing = FluidTickPacing.Paused;
                    Measuring = false;
                    UpdateCapture();
                    break;
            }
        }

        // Adds one measured frame: its length, the fluid update time and the chunk upload time
        public void RecordFrame(float frameMs, double fluidUpdateMs, double fluidUploadMs)
        {
            frames++;
            measuredMs += frameMs;
            updateMs += fluidUpdateMs;
            updateMaxMs = Math.Max(updateMaxMs, fluidUpdateMs);
            uploadMs += fluidUploadMs;
            peakSimulated = Math.Max(peakSimulated, Handler.solver.Count);
        }

        private void StartNext()
        {
            if (queue.Count == 0)
                return;
            (runScenario, runMode) = queue.Dequeue();
            runCaptures = captureImages;

            WorldHandler world = App.worldHandler;
            world.LoadEmptyTestScene();
            world.BuildBasinTestFloor();
            Settings.data.fluid.mode = FluidSimulationMode.SparseEulerian;
            world.worldData.ApplyFluidSimulationMode(FluidSimulationMode.SparseEulerian);

            SparseFluidHandler handler = Handler;
            handler.ClearAll();
            handler.loggingEnabled = false;
            handler.emitterSpeed = TapSpeed;
            BenchmarkArm.Prepare(handler);
            armName = BenchmarkArm.Name;

            world.GetBasinInterior(out Point3 min, out Point3 max);
            int centerX = (min.X + max.X + 1) / 2, centerZ = (min.Z + max.Z + 1) / 2;
            switch (runScenario)
            {
                case Scenario.Drop:
                    handler.SeedBox(new Point3(centerX - 16, min.Y + 24, centerZ - 16), new Point3(centerX + 15, min.Y + 55, centerZ + 15));
                    break;
                case Scenario.Tap:
                    handler.PlaceTap(new Point3(centerX, min.Y + 24, min.Z + 4), Vector3.UnitZ);
                    break;
                case Scenario.DamBreak:
                    handler.SeedBox(min, new Point3(min.X + 31, min.Y + 15, max.Z));
                    break;
            }

            savedFov ??= Settings.data.general.fov;
            Settings.data.general.fov = CameraFov;
            (Vector3 cameraOffset, Vector3 targetOffset) = cameras[runScenario];
            Vector3 basinMin = new Vector3(min.X, min.Y, min.Z);
            WorldRender.camera.SetPos(basinMin + cameraOffset);
            WorldRender.camera.SetDir(Vector3.Normalize(targetOffset - cameraOffset));

            handler.pacing = FluidTickPacing.Paused;
            state = State.Warmup;
            stateFrames = 0;
            Measuring = false;
            status = $"{RunName} on {armName}: warming up";
            Console.WriteLine($"BenchmarkRunner: starting {RunName} on {armName}, {handler.solver.Count} cells seeded, captures {(runCaptures ? "on" : "off")}.");
        }

        private void BeginMeasuring()
        {
            FluidBenchmark benchmark = App.worldHandler.worldData.fluidBenchmark;
            benchmark.Stop();
            benchmark.enabled = true;
            benchmark.writeCsv = true;

            startTicks = Handler.ticks;
            clockMs = 0;
            nextCapture = 0;
            frames = 0;
            measuredMs = updateMs = updateMaxMs = uploadMs = 0;
            peakSimulated = Handler.solver.Count;
            images.Clear();
            state = State.Running;
            stateFrames = 0;
        }

        private void BeginCapture()
        {
            state = State.Capturing;
            stateFrames = 0;
            waitingForShot = false;
            resumeFrames = 0;
            Handler.pacing = FluidTickPacing.Paused;
            Measuring = false;
            status = $"{RunName} on {armName}: settling for image {nextCapture + 1}";
        }

        // Waits for the image to settle, asks the renderer for the screenshot, then waits a few frames so the save isn't timed
        private void UpdateCapture()
        {
            PathHandler path = App.worldHandler.pathHandler;
            if (!waitingForShot && resumeFrames == 0 && stateFrames >= SettleFrames)
            {
                long tick = Handler.ticks - startTicks;
                float seconds = setups[runScenario].captureSeconds[nextCapture];
                Directory.CreateDirectory("images");
                string file = Path.Combine("images", $"{RunName}_{armName}_{seconds.ToString("0.##", CultureInfo.InvariantCulture)}s_t{tick:D4}.png");
                savedScreenshotPath = path.screenshotPath;
                savedScreenshotAtEnd = path.screenShotAtEnd;
                path.screenshotPath = file;
                path.screenShotAtEnd = true;
                path.isFinalFrame = true;
                waitingForShot = true;
                images.Add(file);
                Console.WriteLine($"BenchmarkRunner: image {Path.GetFullPath(file)} ({Handler.DrawnCellCount()} drawn, {Handler.solver.Count} simulated cells)");
            }
            else if (waitingForShot && path.isFinalFrame && stateFrames >= SettleFrames + ShotTimeoutFrames)
            {
                path.isFinalFrame = false;
                Console.WriteLine($"BenchmarkRunner: the renderer didn't save {path.screenshotPath}, continuing without it.");
                images.RemoveAt(images.Count - 1);
            }
            else if (waitingForShot && !path.isFinalFrame)
            {
                path.screenshotPath = savedScreenshotPath;
                path.screenShotAtEnd = savedScreenshotAtEnd;
                waitingForShot = false;
                resumeFrames = ResumeFrames;
            }
            else if (resumeFrames > 0 && --resumeFrames == 0)
            {
                nextCapture++;
                state = State.Running;
                stateFrames = 0;
            }
        }

        // Ends the current run: writes its summary line when it completed, then starts the next queued run, or loads the empty world when none is left
        private void Finish(bool completed)
        {
            SparseFluidHandler handler = Handler;
            handler.pacing = FluidTickPacing.RealTime;
            Measuring = false;
            FluidBenchmark benchmark = App.worldHandler.worldData.fluidBenchmark;
            string csvPath = benchmark.lastCsvPath;
            benchmark.writeCsv = false;
            benchmark.enabled = false;
            benchmark.Stop();
            if (waitingForShot)
            {
                App.worldHandler.pathHandler.screenshotPath = savedScreenshotPath;
                App.worldHandler.pathHandler.screenShotAtEnd = savedScreenshotAtEnd;
                waitingForShot = false;
            }

            if (completed)
            {
                long ticks = handler.ticks - startTicks;
                double seconds = measuredMs / 1000.0;
                string line = string.Join(",", DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture), armName, runScenario, runMode, runCaptures ? 1 : 0,
                    F(seconds), frames, F(frames / Math.Max(seconds, 1e-9)), ticks, F(ticks / Math.Max(seconds, 1e-9)),
                    F(updateMs / Math.Max(frames, 1)), F(updateMaxMs), F(uploadMs / Math.Max(frames, 1)), F(updateMs / Math.Max(ticks, 1)),
                    handler.DrawnCellCount(), handler.solver.Count, peakSimulated, Settings.data.general.lockTo60fps ? 1 : 0,
                    csvPath ?? "", string.Join(" ", images));
                Directory.CreateDirectory("benchmarks");
                string summary = Path.Combine("benchmarks", "summary.csv");
                bool header = !File.Exists(summary);
                using (StreamWriter writer = new StreamWriter(summary, true))
                {
                    if (header)
                        writer.WriteLine("time,arm,scenario,pacing,images,measured_seconds,frames,fps,ticks,ticks_per_second,update_ms_avg,update_ms_max,upload_ms_avg,update_ms_per_tick,final_drawn,final_simulated,peak_simulated,locked_60fps,csv,image_files");
                    writer.WriteLine(line);
                }
                Console.WriteLine($"BenchmarkRunner: {RunName} on {armName} done: {frames / Math.Max(seconds, 1e-9):F1} fps, {ticks} ticks in {seconds:F1} s, {updateMs / Math.Max(ticks, 1):F2} ms fluid update per tick.");
                status = $"Last run: {RunName} on {armName}, {frames / Math.Max(seconds, 1e-9):F1} fps, {ticks} ticks";
            }
            else
                status = "Stopped";

            state = State.Idle;
            if (queue.Count > 0)
                startPending = true;
            else
            {
                if (savedFov.HasValue)
                {
                    Settings.data.general.fov = savedFov.Value;
                    savedFov = null;
                }
                App.worldHandler.LoadEmptyTestScene();
                Settings.data.fluid.mode = FluidSimulationMode.None;
            }
        }

        private static string F(double value) => value.ToString("F3", CultureInfo.InvariantCulture);
    }
}
