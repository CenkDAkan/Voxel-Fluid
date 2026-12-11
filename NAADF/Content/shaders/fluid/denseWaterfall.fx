// The reference thesis's 3D GPU fluid kernels (GPU_3D/*.compute), one pass per reference kernel, used by DenseWaterfall
// Vector fields are float4 (xyz used), the scalar pressure lives in .x of a vector buffer like in the reference

int numVoxelsPerAxis;
float deltaTime;
float3 gravityForce;
float additionalForce;
float alpha;
float beta;
uint isVelocityDiffuse;
float gridCellSize;

float maxDensity;
float alphaScale;
float insideVoxelThreshold;
uint drawWordCount;

RWStructuredBuffer<float4> srcVector;
RWStructuredBuffer<float4> rhsVector;
RWStructuredBuffer<float4> dstVector;
RWStructuredBuffer<float> srcScalar;
RWStructuredBuffer<float> rhsScalar;
RWStructuredBuffer<float> dstScalar;

StructuredBuffer<uint> obstacleIndices;
StructuredBuffer<float4> minBoundsAABB;
StructuredBuffer<float4> maxBoundsAABB;
StructuredBuffer<float4> velocitySources;
StructuredBuffer<uint> densitySources;

RWStructuredBuffer<uint> drawBands; // 4 cells per word, one byte each: 0 = not drawn, else colour band

#define GROUP 8

int IndexFromCoord3D(int x, int y, int z)
{
    return z * numVoxelsPerAxis * numVoxelsPerAxis + y * numVoxelsPerAxis + x;
}

bool OnBoundary(uint3 id)
{
    return id.x <= 0 || id.x >= (uint) (numVoxelsPerAxis - 1)
        || id.y <= 0 || id.y >= (uint) (numVoxelsPerAxis - 1)
        || id.z <= 0 || id.z >= (uint) (numVoxelsPerAxis - 1);
}

bool InDomain(uint3 id)
{
    return id.x < (uint) numVoxelsPerAxis && id.y < (uint) numVoxelsPerAxis && id.z < (uint) numVoxelsPerAxis;
}

// ---------------------------------------------------------------------------------------------------------
// Advection (AdvectionGPUFluidSim3D / DensityAdvectionGPUFluidSim3D)

bool IsInAABB(float3 minBounds, float3 maxBounds, float3 p)
{
    return minBounds.x <= p.x && maxBounds.x >= p.x
        && minBounds.y <= p.y && maxBounds.y >= p.y
        && minBounds.z <= p.z && maxBounds.z >= p.z;
}

float GetMagnitude(float3 v)
{
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

// Index of the cell just outside the obstacle box where the segment from -> to first crosses its surface
int GetNearestVoxelToObstacle(float3 from, float3 to, int obstacleIndex)
{
    const int NO_AXIS = 0;
    const int X_MAX = 1;
    const int X_MIN = 2;
    const int Y_MAX = 3;
    const int Y_MIN = 4;
    const int Z_MAX = 5;
    const int Z_MIN = 6;

    float3 minBounds = minBoundsAABB[obstacleIndex].xyz - 0.5f;
    float3 maxBounds = maxBoundsAABB[obstacleIndex].xyz + 0.5f;

    float t_closest = -10000000;
    float t_closest_dist = 10000000;

    int whichAxis = NO_AXIS;
    bool wasChange = false;

    float3 dir = to - from;

    float magnitude = GetMagnitude(dir);
    if (magnitude == 0)
        return (int) from.x; // the reference returns the float3 'from' here, which converts to its x component

    dir /= magnitude;

    if (dir.x != 0)
    {
        float tx_min = (minBounds.x - from.x) / dir.x;
        float tx_max = (maxBounds.x - from.x) / dir.x;

        if (tx_min > tx_max)
        {
            float tmp = tx_min;
            tx_min = tx_max;
            tx_max = tmp;
            wasChange = true;
        }

        float3 tx_min_point = from + dir * tx_min;
        if (IsInAABB(minBounds, maxBounds, tx_min_point))
        {
            float dist = GetMagnitude(tx_min_point - from);
            if (dist < t_closest_dist)
            {
                t_closest_dist = dist;
                t_closest = tx_min;
                whichAxis = wasChange ? X_MIN : X_MAX;
            }
        }

        float3 tx_max_point = from + dir * tx_max;
        if (IsInAABB(minBounds, maxBounds, tx_max_point))
        {
            float dist = GetMagnitude(tx_max_point - from);
            if (dist < t_closest_dist)
            {
                t_closest_dist = dist;
                t_closest = tx_max;
                whichAxis = wasChange ? X_MAX : X_MIN;
            }
        }
    }

    wasChange = false;

    if (dir.y != 0)
    {
        float ty_min = (minBounds.y - from.y) / dir.y;
        float ty_max = (maxBounds.y - from.y) / dir.y;

        if (ty_min > ty_max)
        {
            float tmp = ty_min;
            ty_min = ty_max;
            ty_max = tmp;
            wasChange = true;
        }

        float3 ty_min_point = from + dir * ty_min;
        if (IsInAABB(minBounds, maxBounds, ty_min_point))
        {
            float dist = GetMagnitude(ty_min_point - from);
            if (dist < t_closest_dist)
            {
                t_closest_dist = dist;
                t_closest = ty_min;
                whichAxis = wasChange ? Y_MIN : Y_MAX;
            }
        }

        float3 ty_max_point = from + dir * ty_max;
        if (IsInAABB(minBounds, maxBounds, ty_max_point))
        {
            float dist = GetMagnitude(ty_max_point - from);
            if (dist < t_closest_dist)
            {
                t_closest_dist = dist;
                t_closest = ty_max;
                whichAxis = wasChange ? Y_MAX : Y_MIN;
            }
        }
    }

    wasChange = false;

    if (dir.z != 0)
    {
        float tz_min = (minBounds.z - from.z) / dir.z;
        float tz_max = (maxBounds.z - from.z) / dir.z;

        if (tz_min > tz_max)
        {
            float tmp = tz_min;
            tz_min = tz_max;
            tz_max = tmp;
            wasChange = true;
        }

        float3 tz_min_point = from + dir * tz_min;
        if (IsInAABB(minBounds, maxBounds, tz_min_point))
        {
            float dist = GetMagnitude(tz_min_point - from);
            if (dist < t_closest_dist)
            {
                t_closest_dist = dist;
                t_closest = tz_min;
                whichAxis = wasChange ? Z_MIN : Z_MAX;
            }
        }

        float3 tz_max_point = from + dir * tz_max;
        if (IsInAABB(minBounds, maxBounds, tz_max_point))
        {
            float dist = GetMagnitude(tz_max_point - from);
            if (dist < t_closest_dist)
            {
                t_closest_dist = dist;
                t_closest = tz_max;
                whichAxis = wasChange ? Z_MAX : Z_MIN;
            }
        }
    }

    float3 intersection;
    if (whichAxis == NO_AXIS)
        intersection = from;
    else
        intersection = from + dir * t_closest;

    if (whichAxis == X_MAX)
        intersection.x += 1;
    else if (whichAxis == X_MIN)
        intersection.x -= 1;
    else if (whichAxis == Y_MAX)
        intersection.y += 1;
    else if (whichAxis == Y_MIN)
        intersection.y -= 1;
    else if (whichAxis == Z_MAX)
        intersection.z += 1;
    else if (whichAxis == Z_MIN)
        intersection.z -= 1;

    return IndexFromCoord3D((int) intersection.x, (int) intersection.y, (int) intersection.z);
}

// Back-traced, clamped source position and its lower corner cell
float3 BackTrace(uint3 id, float3 velocity, out int3 c1)
{
    float N = numVoxelsPerAxis - 2;
    float3 prevPos = float3(id) - velocity * deltaTime;
    prevPos = clamp(prevPos, 0.5f, N + 0.5f);
    c1 = int3(prevPos);
    return prevPos;
}

// Self-advection of velocity: srcVector -> dstVector
[numthreads(GROUP, GROUP, GROUP)]
void advectVelocity(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currIndex = IndexFromCoord3D(id.x, id.y, id.z);
    if (obstacleIndices[currIndex] > 0)
    {
        dstVector[currIndex] = srcVector[currIndex];
        return;
    }

    int3 c1;
    float3 prevPos = BackTrace(id, srcVector[currIndex].xyz, c1);
    int3 c2 = c1 + 1;

    float3 finalQuantity;
    int obstacleIndex = (int) obstacleIndices[IndexFromCoord3D(c1.x, c1.y, c1.z)];
    if (obstacleIndex > 0)
    {
        int index = GetNearestVoxelToObstacle(float3(id), float3(c1), obstacleIndex - 1);
        finalQuantity = srcVector[index].xyz;
    }
    else
    {
        float3 Q1 = srcVector[IndexFromCoord3D(c1.x, c1.y, c1.z)].xyz;
        float3 Q2 = srcVector[IndexFromCoord3D(c1.x, c2.y, c1.z)].xyz;
        float3 Q3 = srcVector[IndexFromCoord3D(c1.x, c1.y, c2.z)].xyz;
        float3 Q4 = srcVector[IndexFromCoord3D(c1.x, c2.y, c2.z)].xyz;
        float3 Q5 = srcVector[IndexFromCoord3D(c2.x, c1.y, c1.z)].xyz;
        float3 Q6 = srcVector[IndexFromCoord3D(c2.x, c2.y, c1.z)].xyz;
        float3 Q7 = srcVector[IndexFromCoord3D(c2.x, c1.y, c2.z)].xyz;
        float3 Q8 = srcVector[IndexFromCoord3D(c2.x, c2.y, c2.z)].xyz;

        float3 t = prevPos - float3(c1);

        float3 QY1 = (1 - t.y) * Q1 + Q2 * t.y;
        float3 QY2 = (1 - t.y) * Q3 + Q4 * t.y;
        float3 QY3 = (1 - t.y) * Q5 + Q6 * t.y;
        float3 QY4 = (1 - t.y) * Q7 + Q8 * t.y;

        float3 QZ1 = (1 - t.z) * QY1 + QY2 * t.z;
        float3 QZ2 = (1 - t.z) * QY3 + QY4 * t.z;

        finalQuantity = (1 - t.x) * QZ1 + QZ2 * t.x;
    }
    dstVector[currIndex] = float4(finalQuantity, 0);
}

// Density advection along rhsVector: srcScalar -> dstScalar
[numthreads(GROUP, GROUP, GROUP)]
void advectDensity(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currIndex = IndexFromCoord3D(id.x, id.y, id.z);
    if (obstacleIndices[currIndex] > 0)
    {
        dstScalar[currIndex] = srcScalar[currIndex];
        return;
    }

    int3 c1;
    float3 prevPos = BackTrace(id, rhsVector[currIndex].xyz, c1);
    int3 c2 = c1 + 1;

    int obstacleIndex = (int) obstacleIndices[IndexFromCoord3D(c1.x, c1.y, c1.z)];
    if (obstacleIndex > 0)
    {
        int index = GetNearestVoxelToObstacle(float3(id), float3(c1), obstacleIndex - 1);
        dstScalar[currIndex] = srcScalar[index];
        return;
    }

    float Q1 = srcScalar[IndexFromCoord3D(c1.x, c1.y, c1.z)];
    float Q2 = srcScalar[IndexFromCoord3D(c1.x, c2.y, c1.z)];
    float Q3 = srcScalar[IndexFromCoord3D(c1.x, c1.y, c2.z)];
    float Q4 = srcScalar[IndexFromCoord3D(c1.x, c2.y, c2.z)];
    float Q5 = srcScalar[IndexFromCoord3D(c2.x, c1.y, c1.z)];
    float Q6 = srcScalar[IndexFromCoord3D(c2.x, c2.y, c1.z)];
    float Q7 = srcScalar[IndexFromCoord3D(c2.x, c1.y, c2.z)];
    float Q8 = srcScalar[IndexFromCoord3D(c2.x, c2.y, c2.z)];

    float3 t = prevPos - float3(c1);

    float QY1 = (1 - t.y) * Q1 + Q2 * t.y;
    float QY2 = (1 - t.y) * Q3 + Q4 * t.y;
    float QY3 = (1 - t.y) * Q5 + Q6 * t.y;
    float QY4 = (1 - t.y) * Q7 + Q8 * t.y;

    float QZ1 = (1 - t.z) * QY1 + QY2 * t.z;
    float QZ2 = (1 - t.z) * QY3 + QY4 * t.z;

    dstScalar[currIndex] = (1 - t.x) * QZ1 + QZ2 * t.x;
}

// ---------------------------------------------------------------------------------------------------------
// Sources (ForceGPUFluidSim3D / DensityForceGPUFluidSim3D)

[numthreads(GROUP, GROUP, GROUP)]
void force(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currentIndex = IndexFromCoord3D(id.x, id.y, id.z);
    if (obstacleIndices[currentIndex] > 0)
        return;

    float3 sourceForce = velocitySources[currentIndex].xyz;
    if (sourceForce.x != 0 || sourceForce.y != 0 || sourceForce.z != 0)
        dstVector[currentIndex] = float4(srcVector[currentIndex].xyz + sourceForce + gravityForce, 0);
    else
        dstVector[currentIndex] = float4(srcVector[currentIndex].xyz + gravityForce, 0);
}

[numthreads(GROUP, GROUP, GROUP)]
void densityForce(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int index = IndexFromCoord3D(id.x, id.y, id.z);
    if (densitySources[index] > 0)
        dstScalar[index] = srcScalar[index] + additionalForce;
    else
        dstScalar[index] = srcScalar[index];
}

// ---------------------------------------------------------------------------------------------------------
// Copies (CopyFloat3BufferOnGPU3D / CopyFloatBufferOnGPU3D)

[numthreads(GROUP, GROUP, GROUP)]
void copyVector(uint3 id : SV_DispatchThreadID)
{
    if (!InDomain(id))
        return;
    int index = IndexFromCoord3D(id.x, id.y, id.z);
    dstVector[index] = srcVector[index];
}

[numthreads(GROUP, GROUP, GROUP)]
void copyScalar(uint3 id : SV_DispatchThreadID)
{
    if (!InDomain(id))
        return;
    int index = IndexFromCoord3D(id.x, id.y, id.z);
    dstScalar[index] = srcScalar[index];
}

// ---------------------------------------------------------------------------------------------------------
// Jacobi iterations (PoissonSolver3D / DensityPoissonSolver3D): x = src, b = rhs, result = dst

[numthreads(GROUP, GROUP, GROUP)]
void poissonSolver(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currIndex = IndexFromCoord3D(id.x, id.y, id.z);
    int leftIndex = IndexFromCoord3D(id.x - 1, id.y, id.z);
    int rightIndex = IndexFromCoord3D(id.x + 1, id.y, id.z);
    int topIndex = IndexFromCoord3D(id.x, id.y + 1, id.z);
    int bottomIndex = IndexFromCoord3D(id.x, id.y - 1, id.z);
    int frontIndex = IndexFromCoord3D(id.x, id.y, id.z + 1);
    int backIndex = IndexFromCoord3D(id.x, id.y, id.z - 1);

    if (isVelocityDiffuse != 0 && obstacleIndices[currIndex] > 0)
    {
        dstVector[currIndex] = rhsVector[currIndex];
        return;
    }

    float3 sum = srcVector[leftIndex].xyz + srcVector[rightIndex].xyz + srcVector[topIndex].xyz + srcVector[bottomIndex].xyz
        + srcVector[frontIndex].xyz + srcVector[backIndex].xyz;
    dstVector[currIndex] = float4((sum + rhsVector[currIndex].xyz * alpha) / beta, 0);
}

[numthreads(GROUP, GROUP, GROUP)]
void densityPoissonSolver(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currIndex = IndexFromCoord3D(id.x, id.y, id.z);
    int leftIndex = IndexFromCoord3D(id.x - 1, id.y, id.z);
    int rightIndex = IndexFromCoord3D(id.x + 1, id.y, id.z);
    int topIndex = IndexFromCoord3D(id.x, id.y + 1, id.z);
    int bottomIndex = IndexFromCoord3D(id.x, id.y - 1, id.z);
    int frontIndex = IndexFromCoord3D(id.x, id.y, id.z + 1);
    int backIndex = IndexFromCoord3D(id.x, id.y, id.z - 1);

    if (obstacleIndices[currIndex] > 0)
    {
        dstScalar[currIndex] = rhsScalar[currIndex];
        return;
    }

    dstScalar[currIndex] = (srcScalar[leftIndex] + srcScalar[rightIndex] + srcScalar[topIndex] + srcScalar[bottomIndex]
        + srcScalar[backIndex] + srcScalar[frontIndex] + rhsScalar[currIndex] * alpha) / beta;
}

// ---------------------------------------------------------------------------------------------------------
// Obstacles (ObstacleBoundaryGPUFluisSim3D): velocity in dstVector and density in dstScalar are cleared inside obstacles

[numthreads(GROUP, GROUP, GROUP)]
void obstacleBoundary(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currentIndex = IndexFromCoord3D(id.x, id.y, id.z);
    if (obstacleIndices[currentIndex] > 0)
    {
        dstVector[currentIndex] = float4(0, 0, 0, 0);
        dstScalar[currentIndex] = 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Projection (Divergence3D / Gradient3D / Subtract3D)

[numthreads(GROUP, GROUP, GROUP)]
void divergence(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currIndex = IndexFromCoord3D(id.x, id.y, id.z);
    int leftIndex = IndexFromCoord3D(id.x - 1, id.y, id.z);
    int rightIndex = IndexFromCoord3D(id.x + 1, id.y, id.z);
    int topIndex = IndexFromCoord3D(id.x, id.y + 1, id.z);
    int bottomIndex = IndexFromCoord3D(id.x, id.y - 1, id.z);
    int frontIndex = IndexFromCoord3D(id.x, id.y, id.z + 1);
    int backIndex = IndexFromCoord3D(id.x, id.y, id.z - 1);

    float div = (srcVector[rightIndex].x - srcVector[leftIndex].x) / (2.0f * gridCellSize)
        + (srcVector[topIndex].y - srcVector[bottomIndex].y) / (2.0f * gridCellSize)
        + (srcVector[frontIndex].z - srcVector[backIndex].z) / (2.0f * gridCellSize);
    dstVector[currIndex] = float4(div, 0, 0, 0);
}

[numthreads(GROUP, GROUP, GROUP)]
void gradient(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int currIndex = IndexFromCoord3D(id.x, id.y, id.z);
    float L = srcVector[IndexFromCoord3D(id.x - 1, id.y, id.z)].x;
    float R = srcVector[IndexFromCoord3D(id.x + 1, id.y, id.z)].x;
    float T = srcVector[IndexFromCoord3D(id.x, id.y + 1, id.z)].x;
    float B = srcVector[IndexFromCoord3D(id.x, id.y - 1, id.z)].x;
    float F = srcVector[IndexFromCoord3D(id.x, id.y, id.z + 1)].x;
    float BACK = srcVector[IndexFromCoord3D(id.x, id.y, id.z - 1)].x;

    dstVector[currIndex] = float4(float3(R - L, T - B, F - BACK) / (2.0f * gridCellSize), 0);
}

// dst = src - rhs
[numthreads(GROUP, GROUP, GROUP)]
void subtract(uint3 id : SV_DispatchThreadID)
{
    if (OnBoundary(id))
        return;

    int index = IndexFromCoord3D(id.x, id.y, id.z);
    dstVector[index] = float4(srcVector[index].xyz - rhsVector[index].xyz, 0);
}

// ---------------------------------------------------------------------------------------------------------
// Drawing (DensityColorVoxelSimulation3D water map + VoxelDataRenderingPreparationShader inside view)

// 0 = not drawn, 1..10 = the water map's fixed bands, 11..14 = its continuous band above 0.45 in four steps
uint DrawBand(uint index)
{
    if (obstacleIndices[index] > 0)
        return 0;

    float a = saturate(srcScalar[index] / maxDensity);
    if (a * alphaScale <= insideVoxelThreshold)
        return 0;

    if (a <= 0.018f) return 1;
    if (a <= 0.025f) return 2;
    if (a <= 0.03f) return 3;
    if (a <= 0.04f) return 4;
    if (a <= 0.05f) return 5;
    if (a <= 0.075f) return 6;
    if (a <= 0.09f) return 7;
    if (a <= 0.15f) return 8;
    if (a <= 0.3f) return 9;
    if (a <= 0.45f) return 10;
    return 11 + min(3u, (uint) ((a - 0.45f) / 0.1375f));
}

[numthreads(64, 1, 1)]
void buildDrawBands(uint3 globalID : SV_DispatchThreadID)
{
    uint word = globalID.x;
    if (word >= drawWordCount)
        return;

    uint cellCount = (uint) (numVoxelsPerAxis * numVoxelsPerAxis * numVoxelsPerAxis);
    uint packed = 0;
    [unroll]
    for (uint i = 0; i < 4; i++)
    {
        uint index = word * 4 + i;
        if (index < cellCount)
            packed |= DrawBand(index) << (8 * i);
    }
    drawBands[word] = packed;
}

technique Tech0
{
    pass AdvectVelocity { ComputeShader = compile cs_5_0 advectVelocity(); }
    pass AdvectDensity { ComputeShader = compile cs_5_0 advectDensity(); }
    pass Force { ComputeShader = compile cs_5_0 force(); }
    pass DensityForce { ComputeShader = compile cs_5_0 densityForce(); }
    pass CopyVector { ComputeShader = compile cs_5_0 copyVector(); }
    pass CopyScalar { ComputeShader = compile cs_5_0 copyScalar(); }
    pass PoissonSolver { ComputeShader = compile cs_5_0 poissonSolver(); }
    pass DensityPoissonSolver { ComputeShader = compile cs_5_0 densityPoissonSolver(); }
    pass ObstacleBoundary { ComputeShader = compile cs_5_0 obstacleBoundary(); }
    pass Divergence { ComputeShader = compile cs_5_0 divergence(); }
    pass Gradient { ComputeShader = compile cs_5_0 gradient(); }
    pass Subtract { ComputeShader = compile cs_5_0 subtract(); }
    pass BuildDrawBands { ComputeShader = compile cs_5_0 buildDrawBands(); }
}
