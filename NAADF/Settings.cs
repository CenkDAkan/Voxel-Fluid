
// BUILD FLAGS START
// NOTE: Make sure they are the same as in "Content/shaders/settings.fxh"

#define ENTITIES
//#define HDR // Note that HDR requires fullscreen

// BUILD FLAGS END


using ImGuiNET;
using NAADF.Gui;
using NAADF.Gui.Main.Debug;
using NAADF.World.Data;
using NAADF.World.Render;
using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace NAADF
{
    public static class BuildFlags
    {
#if ENTITIES
        public const bool Entities = true;
#else
    public const bool Entities = false;
#endif
#if HDR
        public const bool Hdr = true;
#else
        public const bool Hdr = false;
#endif
    }

    public class SettingDataGeneral
    {
        public float exposure = 1.0f;
        public float toneMappingFac = 1.5f;
        public float fov = 90;
        public bool lockTo60fps = false;

        public void RenderImGui()
        {
            if (ImGui.Checkbox("Lock to 60 fps", ref lockTo60fps))
                App.app.IsFixedTimeStep = lockTo60fps;
            ImGui.SliderFloat("Exposure", ref exposure, 0.1f, 10, "%.3g", ImGuiSliderFlags.Logarithmic);
            ImGui.SliderFloat("Tone Mapping", ref toneMappingFac, 0.1f, 10.0f, "%.3g", ImGuiSliderFlags.Logarithmic);
            ImGui.SliderFloat("FOV", ref fov, 1, 120, "%.7g", ImGuiSliderFlags.None);
        }
    }

    public class SettingDataRender
    {
        public bool showSteps = false;
        public RenderVersion version = RenderVersion.Base;
        public SettingDataRenderAlbedo renderAlbedo = new();
        public SettingDataRenderBase renderBase = new();
        public SettingDataRenderPathTracer renderPathTracer = new();

        public void RenderImGui()
        {
            ImGui.Checkbox("Show ray steps", ref showSteps);
            ImGuiCommon.HelperIcon("Shows the amount of steps done during primary ray traversal. Brighter means more steps", 500);
            if (ImGui.BeginCombo("Render version", version.ToString()))
            {
                foreach (RenderVersion curVersion in Enum.GetValues(typeof(RenderVersion)))
                {
                    bool isSelected = version == curVersion;
                    if (ImGui.Selectable(curVersion.ToString(), isSelected))
                    {
                        version = curVersion;
                        WorldRender.ApplyRenderVersion(version);
                    }
                    if (isSelected)
                        ImGui.SetItemDefaultFocus();
                }
                ImGui.EndCombo();
            }

            if (version == RenderVersion.Albedo)
                renderAlbedo.RenderImGui();
            else if (version == RenderVersion.Base)
                renderBase.RenderImGui();
            else
                renderPathTracer.RenderImGui();
        }
    }

    // Selects which fluid comparison approach is live, letting benchmarking/testing switch between them on the fly instead of needing a rebuild per approach
    public class SettingDataFluid
    {
        public FluidSimulationMode mode = FluidSimulationMode.None;
        private int basinFillDepth = 4;
        private float basinTopFill = 1f;
        private bool showDebugTools = false;
        private bool showTestScenes = false;
        private bool showEmitterSettings = false;

        public void RenderImGui()
        {
            RenderScenes();

            ImGui.SeparatorText("Simulation");
            if (ImGui.BeginCombo("Fluid simulation", mode.ToString()))
            {
                foreach (FluidSimulationMode curMode in Enum.GetValues(typeof(FluidSimulationMode)))
                {
                    bool isSelected = mode == curMode;
                    if (ImGui.Selectable(curMode.ToString(), isSelected))
                    {
                        mode = curMode;
                        App.worldHandler.worldData.ApplyFluidSimulationMode(mode);
                    }
                    if (isSelected)
                        ImGui.SetItemDefaultFocus();
                }
                ImGui.EndCombo();
            }
            ImGuiCommon.HelperIcon("Switches the fluid comparison approach in use. Clears whatever the previous approach drew and seeds the new one with a fixed starting scenario. Sparse Eulerian starts empty (in the waterfall scene: with the waterfall inflow on, in the rainy oasis: with the rain on): P drops a blob, T and J place emitters.", 500);

            if (mode == FluidSimulationMode.DenseEulerian || mode == FluidSimulationMode.SparseEulerian)
                RenderBenchmark();
                App.worldHandler.benchmarkRunner.RenderImGui();

            if (mode == FluidSimulationMode.DenseEulerian)
                RenderDense();
            else if (mode == FluidSimulationMode.SparseEulerian)
                RenderSparse();
        }

        // Scene buttons: the demo scenes on one row, the test scenes on a second one behind a checkbox
        private void RenderScenes()
        {
            ImGui.SeparatorText("Scenes");
            if (ImGui.Button("Oasis"))
            {
                App.worldHandler.LoadOasisScene();
                mode = FluidSimulationMode.None;
            }
            ImGuiCommon.HelperIcon("Reloads the original oasis.cvox terrain and resets the fluid mode below to None.", 500);

            ImGui.SameLine();
            if (ImGui.Button("Rainy oasis"))
            {
                App.worldHandler.LoadRainyOasisScene();
                mode = FluidSimulationMode.None;
            }
            ImGuiCommon.HelperIcon("The oasis under a deck of rain clouds with a dimmed sun. Sparse Eulerian rains over the whole oasis from just below the clouds. Resets the fluid mode below to None.", 500);

            ImGui.SameLine();
            if (ImGui.Button("Waterfall"))
            {
                App.worldHandler.LoadWaterfallScene();
                mode = FluidSimulationMode.None;
            }
            ImGuiCommon.HelperIcon("An empty world with only the reference thesis's waterfall terrain: a channel between two banks ending in a cliff, seen from the reference camera. Dense Eulerian then runs the reference's own waterfall simulation, Sparse Eulerian feeds the same channel from the reference's source strips. Resets the fluid mode below to None.", 500);

            ImGui.SameLine();
            ImGui.Checkbox("Test scenes", ref showTestScenes);
            if (!showTestScenes)
                return;

            if (ImGui.Button("Empty world"))
            {
                App.worldHandler.LoadEmptyTestScene(); // resets the world's own activeFluidMode to None internally
                mode = FluidSimulationMode.None;        // keep this combo's displayed selection in sync with that reset
            }
            ImGuiCommon.HelperIcon("Regenerates the world with every voxel cleared - a genuinely blank canvas, no floor, no leftover geometry. Also resets the fluid mode below to None. The floors next to it are built into it.", 500);

            ImGui.SameLine();
            if (ImGui.Button("Flat floor"))
                App.worldHandler.BuildFlatTestFloor();
            ImGuiCommon.HelperIcon("Carves a flat 128x128 reference floor at the empty scene's anchor point. Best used right after \"Empty world\" - carves into whatever terrain is currently there otherwise.", 500);

            ImGui.SameLine();
            if (ImGui.Button("Pit"))
                App.worldHandler.BuildPitTestFloor();
            ImGuiCommon.HelperIcon("A 20x20 inverted (stepped) pyramid - deepest at the center, sloping up to a walled rim - for testing resting fluid. Aim near the center when seeding so the fluid drops into the deepest point. Best used right after \"Empty world\".", 500);

            ImGui.SameLine();
            if (ImGui.Button("Basin"))
                App.worldHandler.BuildBasinTestFloor();
            ImGuiCommon.HelperIcon("A 256x256 flat-bottomed open box with 32-voxel walls, 200 voxels straight ahead of the pit, for testing large volumes of fluid. Holds about 2.1 million cells when full; Sparse Eulerian then shows \"Fill basin\". Best used right after \"Empty world\".", 500);
        }

        private static void RenderBenchmark()
        {
            FluidBenchmark benchmark = App.worldHandler.worldData.fluidBenchmark;
            ImGui.Checkbox("Benchmark log", ref benchmark.enabled);
            ImGuiCommon.HelperIcon("Measures Dense and Sparse Eulerian the same way, from outside their handlers. Once a second: frames and ticks per second, wall-clock ms per frame of the fluid update (simulation, GPU waits, readbacks, voxel edits; average and max), ms per frame of the engine's upload of the edited chunks, drawn cells and simulated cells (dense: the whole domain, sparse: tracked cells). Turn the mode's own logging off while measuring.", 500);
            if (!benchmark.enabled)
                return;
            ImGui.SameLine();
            ImGui.Checkbox("Write CSV", ref benchmark.writeCsv);
            ImGuiCommon.HelperIcon("Also writes the benchmark lines to benchmarks/<scene>_<mode>_<time>.csv next to the executable, one file per run.", 500);
            if (benchmark.lastCsvPath != null)
                ImGui.TextDisabled(benchmark.lastCsvPath);
        }

        private static void RenderDense()
        {
            DenseFluidHandler dense = App.worldHandler.worldData.denseFluidHandler;
            if (dense.WaterfallActive)
            {
                ImGui.Text("Reference waterfall: 120^3 domain, the reference's own kernels and scene settings");
                ImGui.Checkbox("Log waterfall timings", ref dense.logWaterfall);
                ImGuiCommon.HelperIcon("Once a second: ticks and frames, per-frame milliseconds for submitting the ticks (step), waiting for the GPU and reading the drawn cells back (read) and writing changed voxels (apply), drawn cell count and total/peak density. The density readback for the totals costs a few milliseconds once a second.", 500);
                return;
            }

            ImGui.Checkbox("Enable dense gravity", ref dense.enableGravity);
            ImGuiCommon.HelperIcon("Off by default: a freshly placed domain starts suspended so diffusion's spreading effect can be checked in isolation, without racing the still-unimplemented floor-resting behavior at low framerates. Check this to let it fall.", 500);
            if (dense.enableGravity)
            {
                ImGui.Indent();
                ImGui.SliderFloat("Gravity strength", ref dense.gravityStrength, 0f, 100f);
                ImGuiCommon.HelperIcon("Downward acceleration, same arbitrary unit scale as everything else here. Default (20) matches FluidHandler's sparse-particle gravity.", 500);
                ImGui.Unindent();
            }

            ImGui.Checkbox("Enable cohesion", ref dense.enableCohesion);
            ImGuiCommon.HelperIcon("Off by default. Curvature-driven attraction meant to counteract diffusion/advection's spreading - the thesis has no cohesion term at all, this is this project's own addition.", 500);
            if (dense.enableCohesion)
            {
                ImGui.Indent();
                ImGui.SliderFloat("Cohesion strength", ref dense.cohesionCoefficient, 0f, 200f);
                ImGuiCommon.HelperIcon("Sigma in the CSF force formula, same arbitrary unit scale as gravity. Starting value (20) is deliberately far below the derived stability ceiling (~3900) - tune up from here.", 500);

                ImGui.SliderFloat("Cohesion density strength", ref dense.cohesionDensityCoefficient, 0f, 20f);
                ImGuiCommon.HelperIcon("Applied directly to density inside every one of diffusion's 30 Jacobi iterations, giving cohesion the same repeated access diffusion has, instead of one indirect nudge through velocity per tick. Much smaller scale than cohesion strength above - start low, unbounded growth over 30 iterations is the main risk.", 500);

                ImGui.SliderInt("Curvature smooth iterations", ref dense.curvatureSmoothIterations, 0, 20);
                ImGuiCommon.HelperIcon("How many denoising passes the density copy gets before curvature is computed from it. More passes = smoother curvature = less tick-to-tick flicker in which cells cross the visibility threshold, at the cost of blurring the actual interface it's measuring if pushed too high.", 500);

                ImGui.SliderFloat("Curvature smooth blend", ref dense.curvatureSmoothBlend, 0f, 1f);
                ImGuiCommon.HelperIcon("How much of each pass's neighbor average gets blended in (0 = no smoothing, 1 = fully replace with neighbor average each pass). Works together with the iteration count above.", 500);
                ImGui.Unindent();
            }

            ImGui.SliderInt("Domain size", ref dense.domainSize, 4, 128);
            ImGuiCommon.HelperIcon("Cubic domain side length. Doesn't resize the currently placed domain - click \"Replace domain\" (or reselect Dense Eulerian above) to tear down and recreate it at the new size. Large values can make the engine unresponsive.", 500);
            ImGui.SameLine();
            if (ImGui.Button("Replace domain"))
                App.worldHandler.worldData.ApplyFluidSimulationMode(FluidSimulationMode.DenseEulerian);
            ImGuiCommon.HelperIcon("Clears the current domain and places a fresh one at the size set, same as switching the mode above away and back.", 500);
        }

        private void RenderSparse()
        {
            SparseFluidHandler handler = App.worldHandler.worldData.sparseFluidHandler;

            if (App.worldHandler.waterfallSceneLoaded)
                RenderWaterfall(handler);
            if (App.worldHandler.rainyOasisSceneLoaded)
                RenderRainyOasis(handler);

            ImGui.SeparatorText("Physics");
            ImGui.Checkbox("Enable gravity", ref handler.solver.enableGravity);
            ImGuiCommon.HelperIcon("On by default, unlike the dense arm - there's no domain-placement race to avoid here (seeding is explicit, via the P key or the scenes), and the point is watching fluid fall and settle without evaporating.", 500);
            if (handler.solver.enableGravity)
            {
                ImGui.Indent();
                ImGui.SliderFloat("Gravity strength", ref handler.solver.gravityStrength, 0f, 100f);
                ImGuiCommon.HelperIcon("Downward acceleration, same arbitrary unit scale as the other two arms. Default (20) matches both.", 500);
                ImGui.Unindent();
            }
            ImGui.SliderFloat("Velocity damping / sec", ref handler.solver.velocityDampingPerSecond, 0f, 1f);
            ImGuiCommon.HelperIcon("Fraction of velocity retained per second (1 = no damping/frictionless, lower = more viscous). Pressure projection alone only stops motion INTO a wall (free-slip), not sliding along one - without this a settled puddle can slosh along the floor forever instead of coming to rest.", 500);

            ImGui.SeparatorText("Fluid sources");
            ImGui.Text("P = drop a blob, T = tap, J = sprinkler");
            ImGui.Checkbox($"Emitter settings ({handler.Emitters.Count} placed)", ref showEmitterSettings);
            ImGuiCommon.HelperIcon("Shows what new emitters start with, the list of placed emitters and the settings of the selected one.", 500);
            if (showEmitterSettings)
            {
                ImGui.Indent();
                RenderEmitterSettings(handler);
                ImGui.Unindent();
            }

            if (!App.worldHandler.rainyOasisSceneLoaded)
            {
                bool rain = handler.rainEnabled;
                if (ImGui.Checkbox("Rain", ref rain))
                    handler.SetRain(rain);
                ImGuiCommon.HelperIcon("Rains over a square around the ground below the point you aim at when ticking this (20 voxels in front of the camera). Untick and tick again to move it.", 500);
                if (handler.rainEnabled)
                {
                    ImGui.Indent();
                    RainSliders(handler);
                    ImGui.SliderInt("Rain area half size", ref handler.rainHalfSize, 4, 128);
                    ImGui.SliderInt("Rain height", ref handler.rainHeight, 5, 120);
                    ImGuiCommon.HelperIcon("Drops appear this many voxels above the ground found when rain was switched on.", 500);
                    ImGui.Unindent();
                }
            }

            if (App.worldHandler.basinFloorBuilt)
            {
                ImGui.SliderInt("Basin fill depth", ref basinFillDepth, 1, NAADF.World.WorldHandler.basinWallHeight);
                ImGui.SameLine();
                if (ImGui.Button("Fill basin"))
                {
                    App.worldHandler.GetBasinInterior(out NAADF.Common.Point3 basinMin, out NAADF.Common.Point3 basinMax);
                    handler.SeedBox(basinMin, new NAADF.Common.Point3(basinMax.X, basinMin.Y + basinFillDepth - 1, basinMax.Z), showDebugTools ? basinTopFill : 1f);
                }
                ImGuiCommon.HelperIcon("Fills the basin wall to wall with resting fluid up to the chosen depth (65,536 cells per layer).", 500);
            }

            ImGui.SeparatorText("Look");
            ImGui.Checkbox("Colour variation", ref handler.colorVariation);
            ImGuiCommon.HelperIcon("Fluid cells are drawn in shades from deep blue to light cyan, fast-moving ones leaning to foam. Off, all fluid is drawn in plain cyan (cells already drawn keep their shade until redrawn).", 500);
            if (handler.colorVariation)
            {
                ImGui.Indent();
                ImGui.Checkbox("Flow shading", ref handler.flowShading);
                ImGuiCommon.HelperIcon("Shades come from a noise pattern carried along by each cell's velocity, so moving water shows its motion even when its cells stay full. Off, each cell rolls a random shade and only changes it when it speeds up or settles, or for the shimmer.", 500);
                ImGui.SliderFloat("Foam speed", ref handler.foamSpeed, 0f, 30f, "%.1f");
                ImGuiCommon.HelperIcon("Speed in voxels/s above which a cell counts as fast and takes the foam shades.", 500);
                if (!handler.flowShading)
                {
                    ImGui.SliderFloat("Shimmer", ref handler.shimmerPerSecond, 0f, 1f, "%.2f");
                    ImGuiCommon.HelperIcon("Share of the drawn cells that pick a new shade each second, so resting water doesn't look frozen. 0 turns it off.", 500);
                }
                ImGui.Unindent();
            }

            ImGui.Separator();
            if (ImGui.Checkbox("Debugging tools", ref showDebugTools) && !showDebugTools)
                ResetDebugTools();
            ImGuiCommon.HelperIcon("Shows the switches for testing the simulation. Turning this off puts the diagnostic ones back to their defaults: GPU simulation on, self-check, kernel timing and logging off.", 500);
            if (showDebugTools)
                RenderDebugTools();
        }

        private static void RenderWaterfall(SparseFluidHandler waterfall)
        {
            ImGui.SeparatorText("Waterfall");
            ImGui.Checkbox("Waterfall inflow", ref waterfall.waterfallInflow);
            ImGuiCommon.HelperIcon("The reference waterfall's three source strips on the channel floor, held full and flowing along the channel. On when Sparse Eulerian is selected in the waterfall scene.", 500);
            if (waterfall.waterfallInflow)
            {
                ImGui.Indent();
                ImGui.SliderFloat("Inflow speed", ref waterfall.waterfallInflowSpeed, 5f, 62f);
                ImGuiCommon.HelperIcon("Voxels per second the source strips hold. Above 31 (half a cell per tick, the solver's speed limit) only the source cells themselves move faster.", 500);
                ImGui.Unindent();
            }
            ImGui.Checkbox("Channel push", ref waterfall.waterfallPush);
            ImGuiCommon.HelperIcon("Like the reference, accelerates all water in the channel (and up to 8 voxels above its banks) along +Z every tick, so it runs as a thin fast sheet instead of filling the channel as a pond.", 500);
            if (waterfall.waterfallPush)
            {
                ImGui.Indent();
                ImGui.SliderFloat("Push acceleration", ref waterfall.waterfallPushAcceleration, 0f, 200f, "%.0f");
                ImGuiCommon.HelperIcon("Voxels/s per second added along the channel, until the water reaches the push speed.", 500);
                ImGui.Checkbox("Push to inflow speed", ref waterfall.waterfallPushMatchesInflow);
                ImGuiCommon.HelperIcon("The push drives the water up to the inflow speed (at most 31), so it never slows down in the channel and its surface stays flat. Off, the push speed below is used; a push speed below the inflow speed makes the water slow down and pile up towards the lip, which shows as voxel steps.", 500);
                if (!waterfall.waterfallPushMatchesInflow)
                {
                    ImGui.SliderFloat("Push speed", ref waterfall.waterfallPushSpeed, 1f, 31f, "%.1f");
                    ImGuiCommon.HelperIcon("Speed in voxels/s the push drives the channel's water up to.", 500);
                }
                ImGui.Unindent();
            }
        }

        private static void RenderRainyOasis(SparseFluidHandler handler)
        {
            ImGui.SeparatorText("Rainy oasis");
            bool rain = handler.rainEnabled && handler.rainOverArea;
            if (ImGui.Checkbox("Rain over the oasis", ref rain))
            {
                if (rain)
                    handler.StartAreaRain(RainyOasisScene.RainMin, RainyOasisScene.RainMax, RainyOasisScene.RainTopY);
                else
                    handler.SetRain(false);
            }
            ImGuiCommon.HelperIcon("Drops start just below the cloud base at random points over the whole oasis model. On when Sparse Eulerian is selected in this scene, with the scene's drop rate, size and speed; the scene also sets velocity damping to 0.9 so drops reach the solver's 31 voxels/s limit (the previous damping comes back when the mode is switched or another scene is loaded).", 500);
            if (rain)
            {
                ImGui.Indent();
                RainSliders(handler);
                ImGui.SliderInt("Start above ground", ref handler.rainAreaHeightAboveGround, 0, 300);
                ImGuiCommon.HelperIcon("Drops start this many voxels above the ground (or roof) below them instead of at the cloud base; 0 starts them at the cloud base. Falling water slows to about 16 voxels/s, so a drop from the clouds is in the air for ~17 s, and every airborne drop keeps several 8^3 bricks alive: a lower start costs far less per drop.", 500);
                ImGui.Unindent();
            }
            ImGui.SliderFloat("Sun brightness", ref UiSkyDebug.skySunIntensity, 0.1f, 20f, "%.2f", ImGuiSliderFlags.Logarithmic);
            ImGuiCommon.HelperIcon("The sun's intensity (the same value as in the Sky Debug window). The scene dims it to 3; the clear oasis uses 10. Leaving the scene gives back the value it had before.", 500);
        }

        // Rate, drop size and speed, shared by the rain around the aim point and the rain over the oasis
        private static void RainSliders(SparseFluidHandler handler)
        {
            ImGui.SliderFloat("Drops per second", ref handler.rainDropsPerSecond, 0.5f, 1000f, "%.1f", ImGuiSliderFlags.Logarithmic);
            ImGui.SliderInt("Drop size", ref handler.rainDropSize, 1, 4);
            ImGuiCommon.HelperIcon("Side length of each cubic drop in voxels. Drops smaller than 3 smear out below the drawing threshold within a few ticks and fall unseen.", 500);
            ImGui.SliderFloat("Drop speed", ref handler.rainDropSpeed, 0f, 30f, "%.1f");
            ImGuiCommon.HelperIcon("Downward speed the drops start with, in voxels/s. Damping then brings falling water towards about 16 voxels/s.", 500);
        }

        // New emitter defaults, the placed emitters and the selected one's settings
        private static void RenderEmitterSettings(SparseFluidHandler emitterHandler)
        {
            ImGui.Text("New emitters");
            ImGui.SliderFloat("Emitter speed", ref emitterHandler.emitterSpeed, 0f, 30f);
            ImGuiCommon.HelperIcon("Launch speed given to new emitters, in voxels/s. Speeds above ~31 are capped by the per-tick velocity clamp.", 500);
            NozzleSizeCombo("Nozzle size", ref emitterHandler.emitterNozzleRadius);
            ImGui.SliderFloat("Sprinkler arc", ref emitterHandler.sprinklerArcDegrees, 0f, 360f);
            ImGui.SliderFloat("Sprinkler sweep speed", ref emitterHandler.sprinklerAngularSpeedDegPerSec, 0f, 360f);
            ImGui.SliderFloat("Sprinkler tilt", ref emitterHandler.sprinklerTiltDegrees, 0f, 89f);
            ImGuiCommon.HelperIcon("Arc (degrees), sweep speed (degrees/s) and upward tilt (degrees) given to new sprinklers. New taps fire horizontally. Each emitter can be changed afterwards below.", 500);

            EmitterList(emitterHandler);

            if (ImGui.Button("Remove all emitters"))
                emitterHandler.RemoveAllEmitters();
        }

        // Testing switches and tuning values of the sparse Eulerian simulation
        private void RenderDebugTools()
        {
            SparseFluidHandler handler = App.worldHandler.worldData.sparseFluidHandler;
            ImGui.Indent();

            ImGui.Checkbox("Fluid logging", ref handler.loggingEnabled);
            ImGuiCommon.HelperIcon("Prints the simulation's tick, volume and timing figures and its events to the console. While off, none of that work is done. The GPU self-check and kernel timing print their lines either way.", 500);

            ImGui.Checkbox("GPU simulation", ref handler.gpuEnabled);
            ImGui.SameLine();
            ImGui.Checkbox("GPU self-check", ref handler.gpuSelfCheck);
            ImGui.SameLine();
            ImGui.Checkbox("GPU kernel timing", ref handler.gpuMeasureKernels);
            ImGuiCommon.HelperIcon("Run the solver as compute shaders (the default; off runs it on the CPU). With the self-check on, the CPU version of every stage runs as well and its result is the one used; the console then reports the differences between the two and the time each took, every 125 ticks. Kernel timing adds the time the kernels of each stage take to those lines, at the cost of a slower tick.", 500);

            ImGui.SliderFloat("Draw hysteresis", ref handler.drawHysteresis, 0f, 0.1f, "%.2f");
            ImGuiCommon.HelperIcon("A cell is drawn once its fill rises above 0.5 plus this margin and erased once it falls below 0.5 minus it. 0 draws exactly at 0.5, where a resting layer at half fill flickers.", 500);

            ImGui.SliderFloat("Top layer fill", ref basinTopFill, 0.05f, 1f, "%.2f");
            ImGuiCommon.HelperIcon("Fill of the top layer \"Fill basin\" seeds; 0.50 reproduces the half-full layer flicker. Without the debugging tools the top layer is filled completely.", 500);

            ImGui.SliderInt("Stagnant ticks", ref handler.solver.stagnantTicksBeforeEvaporation, 1, 300);
            ImGuiCommon.HelperIcon("How many CONSECUTIVE ticks a dim (below-visibility) cell must go without gaining any fill before it starts evaporating (or, with gradual evaporation off, is destroyed). Dim cells resting on liquid are never counted.", 500);

            ImGui.Checkbox("Gradual evaporation", ref handler.solver.gradualEvaporation);
            ImGui.SliderFloat("Evaporation per second", ref handler.solver.evaporationPerSecond, 0.005f, 0.5f, "%.3f");
            ImGuiCommon.HelperIcon("On: a stagnant dim cell loses this much fill per second until it is nearly empty. Off: it is removed all at once.", 500);

            ImGui.Checkbox("Extrapolate velocity into air", ref handler.solver.extrapolateIntoAir);
            ImGuiCommon.HelperIcon("Before velocity advection, faces next to the fluid that hold no velocity take the average of their neighbours (Bridson). Lets falling water keep its speed and shape; off, falling water caps at about 12 voxels/s and smears into mist.", 500);

            ImGui.Checkbox("Donor-acceptor fill transport", ref handler.solver.donorAcceptorFill);
            ImGuiCommon.HelperIcon("Fill moves with Hirt and Nichols' donor-acceptor fluxes, limited by flux-corrected transport so no cell overfills: a cell fills up before fluid enters an empty cell ahead of it, which keeps streams and drops sharp. Off: plain donor-cell fluxes, which smear fluid moving diagonally to the grid until streams fade from view.", 500);

            ImGui.SliderFloat("Thin water flow", ref handler.solver.thinWaterFlowPerSecond, 0f, 10f, "%.1f");
            ImGuiCommon.HelperIcon("How fast dim water resting on solid ground flows towards neighbours holding less and over edges, as the fraction per second of the fill difference. 0 turns it off; the water then stays where it landed.", 500);

            ImGui.Unindent();
        }

        private static readonly string[] NozzleSizes = { "1x1", "3x3", "5x5" };

        // Combo choosing a nozzle radius by its cross-section size
        private static void NozzleSizeCombo(string label, ref int radius)
        {
            int current = Math.Clamp(radius, 0, NozzleSizes.Length - 1);
            if (ImGui.BeginCombo(label, NozzleSizes[current]))
            {
                for (int i = 0; i < NozzleSizes.Length; i++)
                {
                    bool isSelected = current == i;
                    if (ImGui.Selectable(NozzleSizes[i], isSelected))
                        radius = i;
                    if (isSelected)
                        ImGui.SetItemDefaultFocus();
                }
                ImGui.EndCombo();
            }
        }

        // The placed emitters, one row each to select it, and the settings of the selected one
        private static void EmitterList(SparseFluidHandler handler)
        {
            IReadOnlyList<SparseFluidHandler.Emitter> emitters = handler.Emitters;
            ImGui.Text($"Emitters ({emitters.Count})");
            ImGuiCommon.HelperIcon("Click an emitter to select it; its marker turns yellow. The selected emitter's settings below apply to it alone.", 500);
            for (int i = 0; i < emitters.Count; i++)
            {
                SparseFluidHandler.Emitter emitter = emitters[i];
                string state = emitter.enabled ? "" : " (off)";
                if (ImGui.Selectable($"#{i + 1} {emitter.kind} at {emitter.position.X}, {emitter.position.Y}, {emitter.position.Z}{state}##emitter{i}", handler.SelectedEmitter == i))
                    handler.SelectEmitter(handler.SelectedEmitter == i ? -1 : i);
            }

            int selected = handler.SelectedEmitter;
            if (selected < 0)
                return;

            SparseFluidHandler.Emitter edited = emitters[selected];
            ImGui.Separator();
            ImGui.Text($"Selected: #{selected + 1} {edited.kind}");
            ImGui.Checkbox("Running", ref edited.enabled);
            ImGui.SliderFloat("Speed", ref edited.speed, 0f, 30f);
            ImGui.SliderFloat("Tilt", ref edited.tiltDeg, SparseFluidHandler.MinTilt(edited.kind), 89f);
            ImGuiCommon.HelperIcon("Launch angle above the horizontal in degrees; taps can also aim downwards.", 500);
            NozzleSizeCombo("Nozzle", ref edited.nozzleRadius);
            if (edited.kind == SparseFluidHandler.EmitterKind.Sprinkler)
            {
                ImGui.SliderFloat("Arc", ref edited.arcDeg, 0f, 360f);
                ImGui.SliderFloat("Sweep speed", ref edited.sweepSpeedDeg, 0f, 360f);
            }
            ImGui.SliderFloat("On for (s)", ref edited.onSeconds, 0f, 30f, "%.1f");
            ImGui.SliderFloat("Off for (s)", ref edited.offSeconds, 0f, 30f, "%.1f");
            ImGui.SliderFloat("Start delay (s)", ref edited.startDelaySeconds, 0f, 30f, "%.1f");
            ImGuiCommon.HelperIcon("After the start delay the emitter runs for \"On for\", pauses for \"Off for\", and repeats. \"On for\" 0 keeps it running. The delay and cycle count from placement or from Restart timer.", 500);
            if (ImGui.Button("Restart timer"))
                edited.runSeconds = 0f;
            ImGui.SameLine();
            if (ImGui.Button("Aim along camera"))
                handler.AimEmitterAlongCamera(selected);
            ImGuiCommon.HelperIcon("Points the emitter the way the camera looks: its facing and its tilt (sprinklers only tilt upwards).", 500);
            ImGui.SameLine();
            if (ImGui.Button("Remove emitter"))
                handler.RemoveEmitter(selected);
            ImGui.Separator();
        }

        // Diagnostic switches back to their defaults
        private static void ResetDebugTools()
        {
            SparseFluidHandler handler = App.worldHandler.worldData.sparseFluidHandler;
            handler.loggingEnabled = false;
            handler.gpuEnabled = true;
            handler.gpuSelfCheck = false;
            handler.gpuMeasureKernels = false;
        }
    }

    public class SettingData
    {
        public SettingDataGeneral general = new();
        public SettingDataRender render = new();
        public SettingDataFluid fluid = new();

        public void RenderImGui()
        {
            if (ImGui.Button("Save"))
                Settings.Save();

            ImGui.Spacing();
            ImGui.Separator();
            ImGui.Spacing();

            if (ImGui.BeginTabBar("SettingsTabs"))
            {
                if (ImGui.BeginTabItem("Render"))
                {
                    render.RenderImGui();
                    ImGui.EndTabItem();
                }
                if (ImGui.BeginTabItem("General"))
                {
                    general.RenderImGui();
                    ImGui.EndTabItem();
                }
                if (ImGui.BeginTabItem("Fluid"))
                {
                    fluid.RenderImGui();
                    ImGui.EndTabItem();
                }

                ImGui.EndTabBar();
            }
        }

        public string getJson()
        {
            return JsonSerializer.Serialize(this, new JsonSerializerOptions { IncludeFields = true });
        }

        public static SettingData fromJson(string json)
        {
            return JsonSerializer.Deserialize<SettingData>(json, new JsonSerializerOptions { IncludeFields = true });
        }
    }

    public static class Settings
    {
        public static SettingData data = new SettingData();
        public static bool isOpen = true;

        public static void Load()
        {
            if (File.Exists("settings.json"))
                data = SettingData.fromJson(File.ReadAllText("settings.json"));
        }

        public static void Save()
        {
            File.WriteAllText("settings.json", data.getJson());
        }

        public static void RenderImGui()
        {
            if (!isOpen)
                return;

            ImGui.SetNextWindowSize(new System.Numerics.Vector2(400, 500), ImGuiCond.FirstUseEver);
            ImGui.SetNextWindowPos(new System.Numerics.Vector2(5, 260 + 18), ImGuiCond.FirstUseEver);
            if (ImGui.Begin("Settings", ref isOpen))
            {
                data.RenderImGui();
            }
            ImGui.End();
        }
    }
}
