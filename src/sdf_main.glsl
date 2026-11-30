// Task 09: SDF Art - Festive New Year Big-Eyed Green Monster
// References:
// - Distance Functions: https://iquilezles.org/articles/distfunctions/
// - Smooth Minimum:     https://iquilezles.org/articles/smin/
// - SDF Normals:        https://iquilezles.org/articles/normalsSDF/
// - Soft Shadows:       https://iquilezles.org/articles/rmshadows/

#define PI  3.14159265359
#define TAU 6.28318530718
#define MAX_DIST 35.0

// Material IDs for per-material specular, emissive & SSS shading
#define MAT_SKIN      0
#define MAT_EYE       1
#define MAT_FANG      2
#define MAT_TONGUE    3
#define MAT_MOUTH     4
#define MAT_HORN      5
#define MAT_HAT_RED   6
#define MAT_HAT_FUR   7
#define MAT_SCARF     8
#define MAT_SNOW      9
#define MAT_TREE      10
#define MAT_ORNAMENT  11
#define MAT_STAR      12
#define MAT_GIFT      13
#define MAT_RIBBON    14
#define MAT_CANDY     15

const vec3  EYE_CENTER = vec3(0.114, 0.720, 0.172);
const float EYE_RADIUS = 0.112;

// -----------------------------------------------------------------------------
// Math & SDF Primitives
// -----------------------------------------------------------------------------

mat2 rot2(float a)
{
    float c = cos(a);
    float s = sin(a);
    return mat2(c, -s, s, c);
}

// sphere with center in (0, 0, 0)
float sdSphere(vec3 p, float r)
{
    return length(p) - r;
}

// XZ plane
float sdPlane(vec3 p)
{
    return p.y;
}

// https://iquilezles.org/articles/distfunctions/
float sdEllipsoid(vec3 p, vec3 r)
{
    float k0 = length(p / r);
    float k1 = length(p / (r * r));
    return k0 * (k0 - 1.0) / max(k1, 1e-6);
}

float sdRoundBox(vec3 p, vec3 b, float r)
{
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float sdTorus(vec3 p, vec2 t)
{
    vec2 q = vec2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

float sdRoundCone(vec3 p, vec3 a, vec3 b, float r1, float r2)
{
    vec3 ba = b - a;
    float l2 = dot(ba, ba);
    float rr = r1 - r2;
    float a2 = l2 - rr * rr;
    float il2 = 1.0 / max(l2, 1e-6);

    vec3 pa = p - a;
    float y = dot(pa, ba);
    float z = y - l2;
    vec3 d = pa * l2 - ba * y;
    float x2 = dot(d, d);
    float y2 = y * y * l2;
    float z2 = z * z * l2;

    float k = sign(rr) * rr * rr * x2;
    if (sign(z) * a2 * z2 > k) return sqrt(max(0.0, x2 + z2)) * il2 - r2;
    if (sign(y) * a2 * y2 < k) return sqrt(max(0.0, x2 + y2)) * il2 - r1;
    return (sqrt(max(0.0, x2 * a2 * il2)) + y * rr) * il2 - r1;
}

// 3D 5-pointed star SDF for Christmas tree topper
float sdStar3D(vec3 p, float r, float rf)
{
    const vec2 k1 = vec2(0.809016994375, -0.587785252292);
    const vec2 k2 = vec2(-k1.x, k1.y);
    vec2 q = p.xy;
    q.x = abs(q.x);
    q -= 2.0 * max(dot(k1, q), 0.0) * k1;
    q -= 2.0 * max(dot(k2, q), 0.0) * k2;
    q.x = abs(q.x);
    q.y -= r;
    vec2 ba = rf * vec2(-k1.y, k1.x) - vec2(0.0, 1.0);
    float h = clamp(dot(q, ba) / dot(ba, ba), 0.0, r);
    float d2 = length(q - ba * h) * sign(q.y * ba.x - q.x * ba.y);
    return length(vec2(max(d2, 0.0), max(abs(p.z) - 0.012, 0.0))) +
           min(max(d2, abs(p.z) - 0.012), 0.0) - 0.005;
}

// https://iquilezles.org/articles/smin/
float smin(float a, float b, float k)
{
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

vec2 sminH(float a, float b, float k)
{
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return vec2(mix(b, a, h) - k * h * (1.0 - h), h);
}

float smax(float a, float b, float k)
{
    float h = clamp(0.5 - 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) + k * h * (1.0 - h);
}

vec2 opSmoothSub(float d1, float d2, float k)
{
    float h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    return vec2(mix(d2, -d1, h) + k * h * (1.0 - h), h);
}

// -----------------------------------------------------------------------------
// Noise Helpers (Snow, Aurora, Pine Dusting, Sky Stars)
// -----------------------------------------------------------------------------

float hash21(vec2 p)
{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float valueNoise2(vec2 p)
{
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm2(vec2 p)
{
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 3; i++) {
        v += amp * valueNoise2(p);
        p = p * 2.03 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

// -----------------------------------------------------------------------------
// Animation & Character Pose Helpers
// -----------------------------------------------------------------------------

// косинус который пропускает некоторые периоды, удобно чтобы махать ручкой не все время
float lazycos(float angle)
{
    int nsleep = 6;

    int iperiod = int(max(angle, 0.0) / TAU) % nsleep;
    if (iperiod < 3) {
        return cos(angle);
    }

    return 1.0;
}

void getMonsterPose(
    float t,
    out float armRaise,
    out float handWave,
    out float blink,
    out float breath,
    out float tailWag,
    out float pomBounce)
{
    float angle = max(t, 0.0) * 4.2 + 2.5;
    float cycle = mod(angle, 6.0 * TAU) / TAU;

    // Smooth arm lift/lower envelope over 3 active periods
    armRaise = smoothstep(0.0, 0.45, cycle) * (1.0 - smoothstep(2.55, 3.0, cycle));
    handWave = sin(cycle * TAU * 2.0) * armRaise;

    // Periodic tail wag via lazycos
    tailWag = 0.045 * sin(t * 5.0) * (0.35 + 0.65 * (0.5 - 0.5 * lazycos(angle * 0.5)));

    // Natural single + double eye blink every 4.2 seconds
    float bc = mod(t + 0.5, 4.2);
    float k1 = (bc - 1.60) / 0.080;
    float k2 = (bc - 3.45) / 0.075;
    float k3 = (bc - 3.72) / 0.075;
    float b1 = exp(-k1 * k1);
    float b2 = exp(-k2 * k2);
    float b3 = exp(-k3 * k3);
    blink = clamp(max(b1, max(b2, b3)), 0.0, 1.0);

    breath = sin(t * 2.6);
    // Secondary follow-through bounce on Santa hat pom-pom
    pomBounce = sin(t * 2.6 - 0.7) * 0.015 + handWave * 0.012;
}

vec3 getSparkPos(float t)
{
    return vec3(
        0.54 * sin(t * 0.85),
        0.74 + 0.15 * sin(t * 1.45 + 0.5),
        0.55 + 0.22 * cos(t * 0.85)
    );
}

vec3 getGazeTarget(float t)
{
    vec3 camFocus = vec3(0.0, 0.70, 1.85);
    vec3 spark = getSparkPos(t);
    return mix(camFocus, spark, 0.55);
}

vec3 toUpperBody(vec3 p, float armRaise, float breath)
{
    vec3 pivot = vec3(0.0, 0.22, 0.0);
    vec3 pu = p - pivot;
    pu.xy = rot2(-0.045 * armRaise) * pu.xy;
    pu += pivot;
    pu.y -= 0.012 * breath;
    return pu;
}

vec3 toHatSpace(vec3 pu)
{
    vec3 hp = pu - vec3(0.0, 0.875, -0.015);
    hp.xy = rot2(-0.18) * hp.xy;
    hp.yz = rot2(0.10) * hp.yz;
    return hp;
}

// -----------------------------------------------------------------------------
// Monster Geometry Distance Functions (Single Source of Truth)
// -----------------------------------------------------------------------------

float distMouthCavity(vec3 pu)
{
    vec3 mp = pu - vec3(0.0, 0.510, 0.235);
    mp.y -= 1.15 * mp.x * mp.x;
    return sdEllipsoid(mp, vec3(0.135, 0.066, 0.095)) * 0.72;
}

float distTongue(vec3 pu)
{
    return sdEllipsoid(pu - vec3(0.0, 0.470, 0.215), vec3(0.072, 0.028, 0.065));
}

float distFangs(vec3 pus)
{
    return sdRoundCone(pus, vec3(0.065, 0.556, 0.228), vec3(0.062, 0.516, 0.236), 0.020, 0.006);
}

float distClaws(vec3 ps)
{
    float c1 = sdRoundCone(ps, vec3(0.122, 0.028, 0.195), vec3(0.118, 0.021, 0.220), 0.013, 0.005);
    float c2 = sdRoundCone(ps, vec3(0.162, 0.030, 0.204), vec3(0.162, 0.022, 0.230), 0.014, 0.005);
    float c3 = sdRoundCone(ps, vec3(0.200, 0.027, 0.188), vec3(0.206, 0.020, 0.212), 0.012, 0.005);
    return min(c1, min(c2, c3));
}

float distHorns(vec3 pus)
{
    return sdRoundCone(pus, vec3(0.155, 0.855, -0.010), vec3(0.235, 1.000, 0.020), 0.046, 0.016);
}

float distEyeSphere(vec3 pus)
{
    return sdSphere(pus - EYE_CENTER, EYE_RADIUS);
}

float distHatRed(vec3 pu, float pomBounce)
{
    vec3 hp = toHatSpace(pu);
    vec3 midPt = vec3(-0.08, 0.21, -0.03);
    vec3 tipPt = vec3(-0.29, 0.12 + pomBounce, -0.08);
    float c1 = sdRoundCone(hp, vec3(0.0, 0.01, 0.0), midPt, 0.155, 0.072);
    float c2 = sdRoundCone(hp, midPt, tipPt, 0.072, 0.024);
    return smin(c1, c2, 0.035);
}

float distHatFur(vec3 pu, float pomBounce)
{
    vec3 hp = toHatSpace(pu);
    float furBump = 0.004 * sin(hp.x * 65.0) * sin(hp.y * 65.0) * sin(hp.z * 65.0);
    float dBrim = (sdTorus(hp, vec2(0.160, 0.044)) + furBump) * 0.72;
    float dPom  = (sdSphere(hp - vec3(-0.325, 0.095 + pomBounce, -0.09), 0.050) + furBump) * 0.72;
    return min(dBrim, dPom);
}

float distScarf(vec3 pu, float handWave)
{
    vec3 sp = pu - vec3(0.0, 0.390, 0.0);
    vec3 spScaled = vec3(sp.x, sp.y, sp.z * 1.07);
    float dRing = sdTorus(spScaled, vec2(0.292, 0.044)) * 0.90;

    float flutter = 0.010 * handWave;
    float dTail1 = sdRoundCone(pu, vec3(-0.13, 0.37, 0.265), vec3(-0.16 + flutter, 0.18, 0.295), 0.038, 0.030);
    float dTail2 = sdRoundCone(pu, vec3(-0.06, 0.36, 0.275), vec3(-0.03 + flutter * 0.6, 0.22, 0.305), 0.034, 0.027);
    return smin(dRing, min(dTail1, dTail2), 0.016);
}

float distBodyGeo(
    vec3 p,
    out float mouthFactor,
    out float hornFactor,
    out float cheekFactor,
    out float bellyFactor,
    out float lidCrease)
{
    float armRaise, handWave, blink, breath, tailWag, pomBounce;
    getMonsterPose(iTime, armRaise, handWave, blink, breath, tailWag, pomBounce);

    vec3 pu = toUpperBody(p, armRaise, breath);
    vec3 pus = vec3(abs(pu.x), pu.y, pu.z);
    vec3 ps = vec3(abs(p.x), p.y, p.z);

    // Torso & head pear silhouette
    float dBelly = sdEllipsoid(pu - vec3(0.0, 0.36, 0.0), vec3(0.295, 0.235, 0.260));
    float dHead  = sdEllipsoid(pu - vec3(0.0, 0.67, 0.0), vec3(0.275, 0.255, 0.245));
    float d = smin(dBelly, dHead, 0.12);

    // Soft belly color guide
    float dBellyPatch = sdEllipsoid(pu - vec3(0.0, 0.33, 0.155), vec3(0.19, 0.16, 0.14));
    bellyFactor = 1.0 - smoothstep(-0.02, 0.05, dBellyPatch);

    // Chubby frost-kissed cheeks
    float dCheek = sdSphere(pus - vec3(0.165, 0.555, 0.17), 0.080);
    d = smin(d, dCheek, 0.05);
    cheekFactor = 1.0 - smoothstep(-0.01, 0.048, sdSphere(pus - vec3(0.175, 0.555, 0.215), 0.048));

    // Cute rounded 3D nose bump between eyes
    float dNose = sdEllipsoid(pu - vec3(0.0, 0.615, 0.245), vec3(0.032, 0.022, 0.028));
    d = smin(d, dNose, 0.022);

    // Expressive brow ridge (lifts gently while waving)
    float browLift = 0.010 * armRaise - 0.008 * blink;
    float dBrow = sdRoundCone(pus, vec3(0.035, 0.815 + browLift, 0.175), vec3(0.175, 0.795 + browLift, 0.130), 0.028, 0.018);
    d = smin(d, dBrow, 0.04);

    // Orbital socket cup cradling back/sides of eyeball
    vec3 ep = pus - EYE_CENTER;
    float dEye = sdSphere(ep, EYE_RADIUS);
    float dSocketCup = smax(sdSphere(ep, EYE_RADIUS + 0.015), ep.z - 0.015, 0.012);
    d = smin(d, dSocketCup, 0.035);

    // Planted legs, feet & 3 cute toes
    float dLeg  = sdRoundCone(ps, vec3(0.130, 0.210, 0.000), vec3(0.145, 0.065, 0.015), 0.080, 0.060);
    float dFoot = sdRoundCone(ps, vec3(0.145, 0.062, 0.010), vec3(0.160, 0.048, 0.135), 0.060, 0.046);
    dLeg = smin(dLeg, dFoot, 0.025);
    float dToe1 = sdSphere(ps - vec3(0.125, 0.030, 0.176), 0.025);
    float dToe2 = sdSphere(ps - vec3(0.162, 0.032, 0.184), 0.027);
    float dToe3 = sdSphere(ps - vec3(0.198, 0.029, 0.170), 0.023);
    dLeg = smin(dLeg, min(dToe1, min(dToe2, dToe3)), 0.014);
    d = smin(d, dLeg, 0.045);

    // Left arm (relaxed pose with tapered fingers)
    vec3 laSh = vec3(-0.245, 0.49, 0.01);
    vec3 laEl = vec3(-0.355, 0.36, 0.04);
    vec3 laWr = vec3(-0.325, 0.24, 0.09);
    float dLArm = smin(sdRoundCone(pu, laSh, laEl, 0.060, 0.050),
                       sdRoundCone(pu, laEl, laWr, 0.050, 0.062), 0.02);
    float dLF1 = sdRoundCone(pu, laWr + vec3( 0.016, -0.01, 0.010), laWr + vec3( 0.028, -0.048, 0.032), 0.023, 0.014);
    float dLF2 = sdRoundCone(pu, laWr + vec3(-0.014, -0.01, 0.005), laWr + vec3(-0.022, -0.052, 0.022), 0.023, 0.014);
    dLArm = smin(dLArm, min(dLF1, dLF2), 0.016);

    // Right arm (animated waving with tapered fingers)
    vec3 raSh = vec3(0.245, 0.49, 0.01);
    vec3 raElRest = raSh + vec3(0.11, -0.13, 0.03);
    vec3 raElWave = raSh + vec3(0.15,  0.08, 0.04);
    vec3 raEl = mix(raElRest, raElWave, armRaise);

    vec3 raWrRest = raElRest + vec3(-0.03, -0.12, 0.05);
    vec3 raWrWave = raElWave + vec3(0.03 + 0.08 * handWave, 0.14, 0.03);
    vec3 raWr = mix(raWrRest, raWrWave, armRaise);

    float dRArm = smin(sdRoundCone(pu, raSh, raEl, 0.060, 0.050),
                       sdRoundCone(pu, raEl, raWr, 0.050, 0.062), 0.02);
    vec3 fDir = normalize(mix(vec3(0.0, -1.0, 0.3), vec3(0.15 * handWave, 1.0, 0.1), armRaise));
    float dRF1 = sdRoundCone(pu, raWr + vec3(-0.020, 0.0, 0.0) + 0.010 * fDir,
                                 raWr + vec3(-0.038, 0.0, 0.0) + 0.058 * fDir, 0.024, 0.014);
    float dRF2 = sdRoundCone(pu, raWr + vec3( 0.000, 0.0, 0.0) + 0.010 * fDir,
                                 raWr + vec3( 0.000, 0.0, 0.0) + 0.068 * fDir, 0.025, 0.015);
    float dRF3 = sdRoundCone(pu, raWr + vec3( 0.020, 0.0, 0.0) + 0.010 * fDir,
                                 raWr + vec3( 0.038, 0.0, 0.0) + 0.056 * fDir, 0.024, 0.014);
    dRArm = smin(dRArm, min(dRF1, min(dRF2, dRF3)), 0.022);

    d = smin(d, min(dLArm, dRArm), 0.042);

    // Cute wagging tail & dorsal spines
    float dTail = sdRoundCone(pu, vec3(0.0, 0.21, -0.22), vec3(tailWag, 0.31, -0.42), 0.066, 0.022);
    d = smin(d, dTail, 0.04);
    float dSp1 = sdRoundCone(pu, vec3(0.0, 0.72, -0.21), vec3(0.0, 0.76, -0.30), 0.035, 0.010);
    float dSp2 = sdRoundCone(pu, vec3(0.0, 0.56, -0.23), vec3(0.0, 0.59, -0.33), 0.038, 0.010);
    d = smin(d, min(dSp1, dSp2), 0.025);

    // Horns
    float dHorn = distHorns(pus);
    vec2 hBlend = sminH(d, dHorn, 0.022);
    d = hBlend.x;
    hornFactor = 1.0 - hBlend.y;

    // Carve smiling open mouth cavity
    float dMouthCav = distMouthCavity(pu);
    vec2 mSub = opSmoothSub(dMouthCav, d, 0.016);
    d = mSub.x;
    mouthFactor = mSub.y;

    // Carve eyeball recess, then add animated blinking eyelids
    d = max(d, -(dEye + 0.002));
    float aUp = mix(0.85, -0.06, blink);
    float aLo = mix(-0.95, 0.04, blink);
    float cutUp = ep.y * cos(aUp) - ep.z * sin(aUp);
    float cutLo = -(ep.y * cos(aLo) - ep.z * sin(aLo));
    float dLidShell = sdSphere(ep, EYE_RADIUS + 0.014);
    float dLidUp = smax(dLidShell, -cutUp, 0.009);
    float dLidLo = smax(dLidShell, -cutLo, 0.009);
    float dLids = smax(min(dLidUp, dLidLo), -(ep.z + 0.02), 0.01);
    d = smin(d, dLids, 0.016);

    float rimDist = min(abs(cutUp), abs(cutLo));
    lidCrease = (1.0 - smoothstep(0.0, 0.016, rimDist)) *
                (1.0 - smoothstep(0.015, 0.035, abs(length(ep) - (EYE_RADIUS + 0.014))));

    return d;
}

float distMonsterFast(vec3 p)
{
    float dBound = length(p - vec3(0.0, 0.58, 0.0)) - 0.82;
    if (dBound > 0.04) return dBound;

    float armRaise, handWave, blink, breath, tailWag, pomBounce;
    getMonsterPose(iTime, armRaise, handWave, blink, breath, tailWag, pomBounce);
    vec3 pu  = toUpperBody(p, armRaise, breath);
    vec3 pus = vec3(abs(pu.x), pu.y, pu.z);
    vec3 ps  = vec3(abs(p.x), p.y, p.z);

    float mF, hF, cF, bF, lC;
    float d = distBodyGeo(p, mF, hF, cF, bF, lC);
    d = min(d, distTongue(pu));
    d = min(d, distFangs(pus));
    d = min(d, distClaws(ps));
    d = min(d, distEyeSphere(pus));
    d = min(d, distHatRed(pu, pomBounce));
    d = min(d, distHatFur(pu, pomBounce));
    d = min(d, distScarf(pu, handWave));
    return d;
}

// -----------------------------------------------------------------------------
// Winter Environment Geometry (Snowy Drifts, Christmas Tree, Gifts, Candy Cane)
// -----------------------------------------------------------------------------

float distGround(vec3 p)
{
    float r = length(p.xz);
    float driftMask = smoothstep(0.95, 3.8, r);
    float h = 0.13 * (sin(p.x * 0.52) * cos(p.z * 0.50) +
              0.45 * sin(p.x * 1.15 + 1.2) * sin(p.z * 0.95)) * driftMask;

    // Subtle cozy snow indent under monster's feet
    float footL = exp(-dot(p.xz - vec2(-0.155, 0.09), p.xz - vec2(-0.155, 0.09)) * 75.0);
    float footR = exp(-dot(p.xz - vec2( 0.155, 0.09), p.xz - vec2( 0.155, 0.09)) * 75.0);
    h -= 0.012 * (footL + footR);

    return (sdPlane(p) - h) * 0.72;
}

float distTreeOnly(vec3 tp)
{
    float dTrunk = sdRoundCone(tp, vec3(0.0, 0.0, 0.0), vec3(0.0, 0.24, 0.0), 0.075, 0.055);
    float rXZ = length(tp.xz);
    float ang = (rXZ > 1e-4) ? atan(tp.z, tp.x) : 0.0;
    float bough = 0.012 * smoothstep(0.04, 0.25, rXZ);

    float t1 = sdRoundCone(tp, vec3(0.0, 0.18, 0.0), vec3(0.0, 0.58, 0.0), 0.40, 0.14) - bough * cos(ang * 9.0);
    float t2 = sdRoundCone(tp, vec3(0.0, 0.44, 0.0), vec3(0.0, 0.84, 0.0), 0.31, 0.09) - bough * cos(ang * 9.0 + 1.0);
    float t3 = sdRoundCone(tp, vec3(0.0, 0.68, 0.0), vec3(0.0, 1.15, 0.0), 0.22, 0.02) - bough * cos(ang * 8.0 + 2.0);
    return min(dTrunk, min(t1 * 0.62, min(t2 * 0.62, t3 * 0.62)));
}

float distTreeStar(vec3 tp)
{
    vec3 sp = tp - vec3(0.0, 1.21, 0.0);
    sp.xz = rot2(0.35 + 0.25 * sin(iTime * 1.2)) * sp.xz;
    return sdStar3D(sp, 0.075, 0.42);
}

float distTreeOrnaments(vec3 tp, out int ornIdx)
{
    ornIdx = 0;
    float d = 1e10;
    vec3 p0 = vec3( 0.24, 0.25,  0.26);
    vec3 p1 = vec3(-0.26, 0.27,  0.23);
    vec3 p2 = vec3( 0.34, 0.28, -0.05);
    vec3 p3 = vec3( 0.02, 0.43,  0.25);
    vec3 p4 = vec3(-0.22, 0.45,  0.12);
    vec3 p5 = vec3( 0.20, 0.56,  0.16);
    vec3 p6 = vec3(-0.18, 0.57,  0.18);
    vec3 p7 = vec3( 0.11, 0.83,  0.11);

    float d0 = sdSphere(tp - p0, 0.036); if (d0 < d) { d = d0; ornIdx = 0; }
    float d1 = sdSphere(tp - p1, 0.036); if (d1 < d) { d = d1; ornIdx = 1; }
    float d2 = sdSphere(tp - p2, 0.034); if (d2 < d) { d = d2; ornIdx = 2; }
    float d3 = sdSphere(tp - p3, 0.035); if (d3 < d) { d = d3; ornIdx = 3; }
    float d4 = sdSphere(tp - p4, 0.034); if (d4 < d) { d = d4; ornIdx = 4; }
    float d5 = sdSphere(tp - p5, 0.034); if (d5 < d) { d = d5; ornIdx = 5; }
    float d6 = sdSphere(tp - p6, 0.033); if (d6 < d) { d = d6; ornIdx = 6; }
    float d7 = sdSphere(tp - p7, 0.032); if (d7 < d) { d = d7; ornIdx = 7; }
    return d;
}

float distTreeCluster(vec3 p)
{
    vec3 tp = p - vec3(-1.18, 0.0, -1.05);
    float dBound = length(tp - vec3(0.0, 0.62, 0.0)) - 0.82;
    if (dBound > 0.05) return dBound;

    int ornIdx;
    float d = distTreeOnly(tp);
    d = min(d, distTreeStar(tp));
    d = min(d, distTreeOrnaments(tp, ornIdx));
    return d;
}

float distCandyCane(vec3 p)
{
    vec3 cp = p - vec3(-0.64, 0.0, 0.10);
    float dBound = length(cp - vec3(-0.04, 0.14, 0.0)) - 0.24;
    if (dBound > 0.04) return dBound;

    cp.xy = rot2(0.12) * cp.xy;
    float dStick = sdRoundCone(cp, vec3(0.0, -0.02, 0.0), vec3(0.0, 0.22, 0.0), 0.022, 0.022);
    vec3 h = cp - vec3(-0.055, 0.22, 0.0);
    float dHook = smax(sdTorus(h.xzy, vec2(0.055, 0.022)), -h.y, 0.002);
    return min(dStick, dHook);
}

float distGiftBox(vec3 p, vec3 pos, float yaw, vec3 halfExt, float roundR, out float isRibbon)
{
    vec3 gp = p - pos;
    gp.xz = rot2(yaw) * gp.xz;
    float dBox = sdRoundBox(gp, halfExt, roundR);

    vec3 bp = gp - vec3(0.0, halfExt.y + roundR + 0.010, 0.0);
    float dBowL = sdEllipsoid(bp - vec3(-0.026, 0.0, 0.0), vec3(0.030, 0.015, 0.020));
    float dBowR = sdEllipsoid(bp - vec3( 0.026, 0.0, 0.0), vec3(0.030, 0.015, 0.020));
    float dBow  = min(dBowL, dBowR);

    float ribBand = max(smoothstep(0.024, 0.018, abs(gp.x)), smoothstep(0.024, 0.018, abs(gp.z)));
    isRibbon = (dBow < dBox || ribBand > 0.5) ? 1.0 : 0.0;
    return min(dBox, dBow);
}

float distGiftsCluster(vec3 p)
{
    float dBound = length(p - vec3(0.74, 0.10, -0.42)) - 0.42;
    if (dBound > 0.05) return dBound;

    float r1, r2;
    float d1 = distGiftBox(p, vec3(0.86, 0.105, -0.32),  0.35, vec3(0.10, 0.10, 0.10), 0.012, r1);
    float d2 = distGiftBox(p, vec3(0.62, 0.072, -0.58), -0.45, vec3(0.07, 0.07, 0.07), 0.010, r2);
    return min(d1, d2);
}

float mapDist(vec3 p)
{
    float d = distGround(p);
    d = min(d, distTreeCluster(p));
    d = min(d, distCandyCane(p));
    d = min(d, distGiftsCluster(p));
    d = min(d, distMonsterFast(p));
    return d;
}

// -----------------------------------------------------------------------------
// Scene SDFs Returning vec4(distance, color)
// -----------------------------------------------------------------------------

vec4 sdBody(vec3 p)
{
    float armRaise, handWave, blink, breath, tailWag, pomBounce;
    getMonsterPose(iTime, armRaise, handWave, blink, breath, tailWag, pomBounce);
    vec3 pu  = toUpperBody(p, armRaise, breath);
    vec3 pus = vec3(abs(pu.x), pu.y, pu.z);
    vec3 ps  = vec3(abs(p.x), p.y, p.z);

    float mouthFactor, hornFactor, cheekFactor, bellyFactor, lidCrease;
    float dBody = distBodyGeo(p, mouthFactor, hornFactor, cheekFactor, bellyFactor, lidCrease);

    // Subtle organic skin mottling & adorable winter blush
    float mottle = 0.94 + 0.06 * fbm2(pu.xy * 18.0);
    vec3 skinCol  = vec3(0.10, 0.68, 0.13) * mottle;
    vec3 bellyCol = vec3(0.36, 0.78, 0.25);
    vec3 cheekCol = vec3(0.58, 0.24, 0.18);
    vec3 hornCol  = vec3(0.78, 0.62, 0.32);
    vec3 mouthCol = vec3(0.15, 0.02, 0.03);

    vec3 col = mix(skinCol, bellyCol, 0.80 * bellyFactor);
    col = mix(col, cheekCol, 0.45 * cheekFactor);

    // Subtle rosy tip on cute nose bump
    float noseTip = 1.0 - smoothstep(0.0, 0.032, length(pu - vec3(0.0, 0.615, 0.260)));
    col = mix(col, vec3(0.28, 0.56, 0.14), 0.50 * noseTip);

    // Deeper jade-teal accent on dorsal spines & tail
    float backAccent = smoothstep(-0.18, -0.32, pu.z);
    col = mix(col, vec3(0.05, 0.42, 0.18), 0.55 * backAccent);

    // Warm cream horns with subtle ridge bands
    float hornBands = 0.92 + 0.08 * sin(pu.y * 120.0);
    col = mix(col, hornCol * hornBands, smoothstep(0.18, 0.68, hornFactor));

    // Eyelid crease line
    col = mix(col, vec3(0.03, 0.28, 0.05), 0.55 * lidCrease);

    // Mouth cavity interior
    col = mix(col, mouthCol, smoothstep(0.15, 0.65, mouthFactor));

    float d = dBody;

    // Berry-pink tongue
    float dTongue = distTongue(pu);
    if (dTongue < d) {
        d = dTongue;
        col = vec3(0.62, 0.08, 0.14);
    }

    // Two ivory fangs & cute toe claws
    float dFangs = distFangs(pus);
    if (dFangs < d) {
        d = dFangs;
        col = vec3(0.92, 0.88, 0.78);
    }
    float dClaws = distClaws(ps);
    if (dClaws < d) {
        d = dClaws;
        col = vec3(0.86, 0.80, 0.66);
    }

    // Santa Hat (Velvet Crimson Cap + Fluffy White Fur)
    float dHatRed = distHatRed(pu, pomBounce);
    if (dHatRed < d) {
        d = dHatRed;
        float weave = 0.94 + 0.06 * valueNoise2(pu.xy * 45.0);
        col = vec3(0.58, 0.03, 0.04) * weave;
    }

    float dHatFur = distHatFur(pu, pomBounce);
    if (dHatFur < d) {
        d = dHatFur;
        float furTex = 0.92 + 0.08 * valueNoise2(pu.xy * 60.0);
        col = vec3(0.88, 0.91, 0.96) * furTex;
    }

    // Cozy Striped Knitted Winter Scarf
    float dScarf = distScarf(pu, handWave);
    if (dScarf < d) {
        d = dScarf;
        float knit = 0.93 + 0.07 * sin(pu.x * 130.0) * sin(pu.y * 130.0);
        float ringAngle = (length(pu.xz) > 1e-4) ? atan(pu.z, pu.x) : 0.0;
        float ringPhase = (pu.y > 0.345) ? ringAngle * 5.0 : pu.y * 55.0;
        float stripe = sin(ringPhase * 2.0);
        vec3 scarfRed   = vec3(0.58, 0.035, 0.045);
        vec3 scarfCream = vec3(0.88, 0.82, 0.68);
        vec3 scarfCol = mix(scarfRed, scarfCream, smoothstep(-0.15, 0.15, stripe));
        float goldLine = 1.0 - smoothstep(0.0, 0.18, abs(stripe));
        scarfCol = mix(scarfCol, vec3(0.75, 0.56, 0.12), 0.75 * goldLine);
        col = scarfCol * knit;
    }

    return vec4(d, col);
}

vec4 sdEye(vec3 p)
{
    float armRaise, handWave, blink, breath, tailWag, pomBounce;
    getMonsterPose(iTime, armRaise, handWave, blink, breath, tailWag, pomBounce);
    vec3 pu = toUpperBody(p, armRaise, breath);
    vec3 pus = vec3(abs(pu.x), pu.y, pu.z);

    float d = distEyeSphere(pus);

    float side = (pu.x >= 0.0) ? 1.0 : -1.0;
    vec3 ec = vec3(side * EYE_CENTER.x, EYE_CENTER.y, EYE_CENTER.z);
    vec3 n = normalize(pu - ec);

    vec3 lookDir = normalize(getGazeTarget(iTime) - ec);
    lookDir = normalize(mix(vec3(0.0, 0.0, 1.0), lookDir, 0.75));

    vec3 eyeRight = normalize(cross(vec3(0.0, 1.0, 0.0), lookDir));
    vec3 eyeUp = cross(lookDir, eyeRight);

    float theta = acos(clamp(dot(n, lookDir), -1.0, 1.0));
    float u = dot(n, eyeRight);
    float v = dot(n, eyeUp);
    float phi = (length(vec2(u, v)) > 1e-5) ? atan(v, u) : 0.0;

    // Soft sclera
    vec3 col = vec3(0.88, 0.90, 0.92);
    col *= mix(0.74, 1.0, smoothstep(-0.1, 0.5, n.z));

    // Gem-like radial iris
    float irisMask = 1.0 - smoothstep(0.46, 0.485, theta);
    float rNorm = clamp((theta - 0.21) / (0.47 - 0.21), 0.0, 1.0);
    float fibers = 0.5 + 0.5 * sin(phi * 26.0 + sin(phi * 7.0) * 1.5);
    vec3 irisInner = vec3(0.58, 0.42, 0.07);
    vec3 irisOuter = vec3(0.02, 0.22, 0.28);
    vec3 irisCol = mix(irisInner, irisOuter, smoothstep(0.0, 0.85, rNorm));
    irisCol *= 0.82 + 0.34 * fibers * (1.0 - 0.4 * rNorm);
    irisCol = mix(irisCol, vec3(0.010, 0.055, 0.075), smoothstep(0.78, 0.98, rNorm));
    col = mix(col, irisCol, irisMask);

    // Deep pupil
    float pupilMask = 1.0 - smoothstep(0.21, 0.235, theta);
    col = mix(col, vec3(0.005, 0.006, 0.010), pupilMask);

    return vec4(d, col);
}

vec4 sdMonster(vec3 p)
{
    float dBound = length(p - vec3(0.0, 0.58, 0.0)) - 0.82;
    if (dBound > 0.04) return vec4(dBound, vec3(0.0));

    vec4 res = sdBody(p);
    vec4 eye = sdEye(p);
    if (eye.x < res.x) {
        res = eye;
    }
    return res;
}

vec3 getOrnamentColor(int idx, float t)
{
    float twinkle = 0.65 + 0.35 * sin(t * 3.5 + float(idx) * 2.1);
    int c = idx % 3;
    if (c == 0) return vec3(0.85, 0.06, 0.08) * twinkle;
    if (c == 1) return vec3(0.95, 0.72, 0.12) * twinkle;
    return vec3(0.12, 0.72, 0.95) * twinkle;
}

vec4 sdTotal(vec3 p)
{
    // 1. Fresh Winter Snow Ground
    float d = distGround(p);
    float nSnow = fbm2(p.xz * 2.5);
    vec3 col = mix(vec3(0.70, 0.78, 0.90), vec3(0.88, 0.92, 0.98), nSnow);

    // 2. Christmas Tree + Ornaments + Golden Star
    vec3 tp = p - vec3(-1.18, 0.0, -1.05);
    if (length(tp - vec3(0.0, 0.62, 0.0)) <= 0.85) {
        float dT = distTreeOnly(tp);
        if (dT < d) {
            d = dT;
            if (tp.y < 0.21 && length(tp.xz) < 0.085) {
                col = vec3(0.16, 0.08, 0.04);
            } else {
                float needles = fbm2(tp.xz * 18.0 + tp.y * 5.0);
                col = mix(vec3(0.025, 0.15, 0.05), vec3(0.05, 0.25, 0.08), needles);
                float snowDust = smoothstep(0.45, 0.78, needles) * smoothstep(0.18, 0.90, tp.y);
                col = mix(col, vec3(0.82, 0.88, 0.96), 0.72 * snowDust);
            }
        }
        int ornIdx;
        float dO = distTreeOrnaments(tp, ornIdx);
        if (dO < d) {
            d = dO;
            col = getOrnamentColor(ornIdx, iTime);
        }
        float dS = distTreeStar(tp);
        if (dS < d) {
            d = dS;
            col = vec3(1.10, 0.82, 0.18);
        }
    }

    // 3. Peppermint Candy Cane
    if (length(p - vec3(-0.68, 0.14, 0.10)) <= 0.28) {
        float dC = distCandyCane(p);
        if (dC < d) {
            d = dC;
            vec3 cp = p - vec3(-0.64, 0.0, 0.10);
            cp.xy = rot2(0.12) * cp.xy;
            float stripe = sin((cp.y + cp.x) * 78.0);
            col = mix(vec3(0.68, 0.03, 0.04), vec3(0.92, 0.90, 0.88), smoothstep(-0.15, 0.15, stripe));
        }
    }

    // 4. Wrapped New Year Gift Boxes with Ribbons & Bows
    if (length(p - vec3(0.74, 0.10, -0.42)) <= 0.45) {
        float isRib1;
        float dG1 = distGiftBox(p, vec3(0.86, 0.105, -0.32), 0.35, vec3(0.10, 0.10, 0.10), 0.012, isRib1);
        if (dG1 < d) {
            d = dG1;
            col = mix(vec3(0.58, 0.03, 0.05), vec3(0.88, 0.66, 0.14), isRib1);
        }
        float isRib2;
        float dG2 = distGiftBox(p, vec3(0.62, 0.072, -0.58), -0.45, vec3(0.07, 0.07, 0.07), 0.010, isRib2);
        if (dG2 < d) {
            d = dG2;
            col = mix(vec3(0.03, 0.24, 0.54), vec3(0.88, 0.90, 0.95), isRib2);
        }
    }

    // 5. Monster
    vec4 mon = sdMonster(p);
    if (mon.x < d) {
        d = mon.x;
        col = mon.yzw;
    }

    return vec4(d, col);
}

int getMatId(vec3 p)
{
    float dSnow  = distGround(p);
    float dTree  = distTreeCluster(p);
    float dCandy = distCandyCane(p);
    float dGifts = distGiftsCluster(p);
    float dMon   = distMonsterFast(p);

    if (dMon <= dSnow && dMon <= dTree && dMon <= dCandy && dMon <= dGifts) {
        float armRaise, handWave, blink, breath, tailWag, pomBounce;
        getMonsterPose(iTime, armRaise, handWave, blink, breath, tailWag, pomBounce);
        vec3 pu  = toUpperBody(p, armRaise, breath);
        vec3 pus = vec3(abs(pu.x), pu.y, pu.z);
        vec3 ps  = vec3(abs(p.x), p.y, p.z);

        float mouthFactor, hornFactor, cheekFactor, bellyFactor, lidCrease;
        float dBest = distBodyGeo(p, mouthFactor, hornFactor, cheekFactor, bellyFactor, lidCrease);
        int mat = MAT_SKIN;
        if (mouthFactor > 0.5) mat = MAT_MOUTH;
        else if (hornFactor > 0.5) mat = MAT_HORN;

        float dEye    = distEyeSphere(pus);        if (dEye    < dBest) { dBest = dEye;    mat = MAT_EYE; }
        float dFangs  = distFangs(pus);            if (dFangs  < dBest) { dBest = dFangs;  mat = MAT_FANG; }
        float dClaws  = distClaws(ps);             if (dClaws  < dBest) { dBest = dClaws;  mat = MAT_FANG; }
        float dTongue = distTongue(pu);            if (dTongue < dBest) { dBest = dTongue; mat = MAT_TONGUE; }
        float dHatR   = distHatRed(pu, pomBounce); if (dHatR   < dBest) { dBest = dHatR;   mat = MAT_HAT_RED; }
        float dHatF   = distHatFur(pu, pomBounce); if (dHatF   < dBest) { dBest = dHatF;   mat = MAT_HAT_FUR; }
        float dScarf  = distScarf(pu, handWave);   if (dScarf  < dBest) { dBest = dScarf;  mat = MAT_SCARF; }
        return mat;
    }

    if (dTree <= dSnow && dTree <= dCandy && dTree <= dGifts) {
        vec3 tp = p - vec3(-1.18, 0.0, -1.05);
        int ornIdx;
        float dBest = distTreeOnly(tp);
        int mat = MAT_TREE;
        float dO = distTreeOrnaments(tp, ornIdx); if (dO < dBest) { dBest = dO; mat = MAT_ORNAMENT; }
        float dS = distTreeStar(tp);              if (dS < dBest) { mat = MAT_STAR; }
        return mat;
    }

    if (dCandy <= dSnow && dCandy <= dGifts) return MAT_CANDY;

    if (dGifts <= dSnow) {
        float r1, r2;
        float d1 = distGiftBox(p, vec3(0.86, 0.105, -0.32),  0.35, vec3(0.10, 0.10, 0.10), 0.012, r1);
        float d2 = distGiftBox(p, vec3(0.62, 0.072, -0.58), -0.45, vec3(0.07, 0.07, 0.07), 0.010, r2);
        float isRib = (d1 <= d2) ? r1 : r2;
        return (isRib > 0.5) ? MAT_RIBBON : MAT_GIFT;
    }

    return MAT_SNOW;
}

// -----------------------------------------------------------------------------
// Raymarching, Normals, Shadows, AO, Winter Sky, Snowfall & Shading
// -----------------------------------------------------------------------------

// see https://iquilezles.org/articles/normalsSDF/
vec3 calcNormal(vec3 p)
{
    const float h = 0.0004;
    vec3 n = vec3(0.0);
    for (int i = min(iFrame, 0); i < 4; i++) {
        vec3 e = 0.5773 * vec3(
            (i == 0 || i == 3) ? 1.0 : -1.0,
            (i >= 2) ? 1.0 : -1.0,
            (i == 1 || i == 3) ? 1.0 : -1.0
        );
        n += e * mapDist(p + e * h);
    }
    return normalize(n);
}

vec4 raycast(vec3 ray_origin, vec3 ray_direction)
{
    float t = 0.0;
    for (int iter = 0; iter < 120; ++iter) {
        float d = mapDist(ray_origin + t * ray_direction);
        if (d < 0.0007 * max(1.0, t)) {
            vec4 hit = sdTotal(ray_origin + t * ray_direction);
            return vec4(t, hit.yzw);
        }
        t += d;
        if (t > MAX_DIST) break;
    }
    return vec4(-1.0, vec3(0.0));
}

// https://iquilezles.org/articles/rmshadows/
float calcSoftShadow(vec3 ro, vec3 rd, float mint, float maxt, float k)
{
    float res = 1.0;
    float t = mint;
    float ph = 1e10;
    for (int i = 0; i < 32; i++) {
        float h = mapDist(ro + rd * t);
        float y = h * h / (2.0 * ph);
        float d = sqrt(max(0.0, h * h - y * y));
        res = min(res, k * d / max(1e-4, t - y));
        ph = h;
        t += clamp(h, 0.01, 0.25);
        if (res < 0.005 || t > maxt) break;
    }
    res = clamp(res, 0.0, 1.0);
    return res * res * (3.0 - 2.0 * res);
}

float calcAO(vec3 pos, vec3 nor)
{
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 0; i < 5; i++) {
        float h = 0.01 + 0.11 * float(i) / 4.0;
        float d = mapDist(pos + h * nor);
        occ += (h - d) * sca;
        sca *= 0.75;
    }
    return clamp(1.0 - 2.4 * occ, 0.0, 1.0);
}

vec3 renderWinterSky(vec3 rd)
{
    float hZenith = smoothstep(0.0, 0.72, max(rd.y, 0.0));
    vec3 skyCol = mix(vec3(0.14, 0.18, 0.34), vec3(0.012, 0.028, 0.11), hZenith);

    // Frosty lavender-peach twilight glow near horizon
    float hor = pow(clamp(1.0 - max(rd.y, 0.0), 0.0, 1.0), 4.5);
    skyCol = mix(skyCol, vec3(0.32, 0.24, 0.40), 0.65 * hor);

    if (rd.y > 0.01) {
        // Twinkling starry night sky
        vec2 starUV = rd.xz / (rd.y + 0.35) * 45.0;
        vec2 sCell = floor(starUV);
        vec2 sFrac = fract(starUV) - 0.5;
        float rnd = hash21(sCell);
        if (rnd > 0.94) {
            vec2 off = (vec2(hash21(sCell + 11.3), hash21(sCell + 27.9)) - 0.5) * 0.6;
            float dStar = length(sFrac - off);
            float twinkle = 0.55 + 0.45 * sin(iTime * 3.0 + rnd * 90.0);
            float starBright = smoothstep(0.18, 0.02, dStar) * smoothstep(0.02, 0.22, rd.y) * twinkle;
            skyCol += vec3(0.85, 0.92, 1.05) * starBright * 1.1;
        }

        // Shimmering Aurora Borealis ribbons
        vec2 aurUV = rd.xz / (rd.y + 0.22);
        float w1 = sin(aurUV.x * 1.4 + iTime * 0.22 + fbm2(aurUV * 0.8 + iTime * 0.04) * 3.2);
        float aurBand = exp(-w1 * w1 * 5.0) * smoothstep(0.05, 0.25, rd.y) * (1.0 - smoothstep(0.45, 0.80, rd.y));
        vec3 aurCol = mix(vec3(0.05, 0.68, 0.42), vec3(0.32, 0.18, 0.65), clamp(rd.y * 2.2 - 0.2, 0.0, 1.0));
        skyCol += aurCol * aurBand * 0.52;
    }

    return skyCol;
}

// Gentle parallax snowfall overlay
float fallingSnowLayer(vec2 uv, float scale, float speed, float t)
{
    vec2 p = uv * scale;
    p.y += t * speed;
    p.x += sin(t * 0.6 + p.y * 0.8) * 0.35;
    vec2 cell = floor(p);
    vec2 f = fract(p) - 0.5;
    float r = hash21(cell);
    if (r < 0.72) return 0.0;
    vec2 offset = (vec2(hash21(cell + 3.1), hash21(cell + 7.7)) - 0.5) * 0.65;
    offset.x += 0.12 * sin(t * 1.8 + r * 30.0);
    float d = length(f - offset);
    float radius = mix(0.05, 0.11, fract(r * 13.7));
    return smoothstep(radius, radius * 0.25, d) * (0.45 + 0.55 * fract(r * 7.3));
}

vec3 acesFilm(vec3 x)
{
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec2 uv = fragCoord / iResolution.y;
    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);

    // Camera (hero framing by default; drag mouse to inspect 360 degrees!)
    float yaw = 0.0;
    float pitch = 0.06;
    if (iMouse.z > 0.0 || length(iMouse.xy) > 2.0) {
        vec2 m = iMouse.xy / iResolution.xy;
        yaw = (m.x - 0.5) * TAU;
        pitch = clamp((m.y - 0.35) * 1.4, -0.08, 0.75);
    }

    vec3 target = vec3(-0.04, 0.54, -0.05);
    float camDist = 1.68;
    vec3 ray_origin = target + camDist * vec3(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw));
    ray_origin.y = max(ray_origin.y, 0.14);

    vec3 fwd = normalize(target - ray_origin);
    vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, fwd);
    float focalLen = 0.88;
    vec3 ray_direction = normalize((uv.x - 0.5 * wh.x) * right + (uv.y - 0.5 * wh.y) * up + focalLen * fwd);

    vec3 moonDir   = normalize(vec3(0.60, 0.76, 0.60));
    vec3 rimDir    = normalize(vec3(-0.65, 0.45, -0.75));
    vec3 treeStarP = vec3(-1.18, 1.21, -1.05);
    vec3 sparkPos  = getSparkPos(iTime);

    vec4 res = raycast(ray_origin, ray_direction);
    vec3 skyCol = renderWinterSky(ray_direction);
    vec3 col = skyCol;
    float hitT = MAX_DIST;

    if (res.x > 0.0) {
        hitT = res.x;
        vec3 p = ray_origin + hitT * ray_direction;
        vec3 N = calcNormal(p);
        vec3 V = -ray_direction;
        vec3 albedo = res.yzw;
        int matId = getMatId(p);

        float ao = calcAO(p, N);
        float shadow = calcSoftShadow(p + N * 0.008, moonDir, 0.015, 6.5, 12.0);

        float specPow = 24.0;
        float specStr = 0.15;
        float sssStr  = 0.32;
        if (matId == MAT_EYE) {
            specPow = 240.0;
            specStr = 1.35;
            sssStr  = 0.0;
        } else if (matId == MAT_FANG || matId == MAT_HORN || matId == MAT_ORNAMENT || matId == MAT_RIBBON || matId == MAT_CANDY) {
            specPow = 90.0;
            specStr = 0.55;
            sssStr  = 0.15;
        } else if (matId == MAT_HAT_FUR || matId == MAT_SCARF || matId == MAT_HAT_RED) {
            specPow = 12.0;
            specStr = 0.06;
            sssStr  = 0.25;
        } else if (matId == MAT_SNOW) {
            specPow = 18.0;
            specStr = 0.10;
            sssStr  = 0.12;
        } else if (matId == MAT_TREE) {
            specPow = 16.0;
            specStr = 0.08;
            sssStr  = 0.20;
        } else if (matId == MAT_MOUTH) {
            specPow = 10.0;
            specStr = 0.04;
            sssStr  = 0.0;
        }

        // 1. Crisp warm-silver winter key light + subsurface wrap
        float ndl = max(dot(N, moonDir), 0.0);
        float wrap = clamp((dot(N, moonDir) + 0.45) / 1.45, 0.0, 1.0);
        vec3 lin = vec3(0.0);
        lin += vec3(0.98, 0.98, 1.08) * ndl * shadow;
        lin += vec3(0.24, 0.30, 0.38) * wrap * sssStr * (0.35 + 0.65 * shadow) * ao;

        // 2. Cool twilight sky fill & snowy ground bounce
        float skyFill = 0.5 + 0.5 * N.y;
        lin += vec3(0.20, 0.32, 0.58) * skyFill * ao;
        float bounce = clamp(-N.y * 0.5 + 0.5, 0.0, 1.0);
        lin += vec3(0.22, 0.28, 0.40) * bounce * ao;

        // 3. Soft frosty/aurora rim light & plush skin fuzz
        float fresnel = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.0);
        float rimMask = max(dot(N, rimDir), 0.0) * 0.5 + 0.5;
        lin += vec3(0.25, 0.60, 0.52) * fresnel * rimMask * ao * ((matId == MAT_SNOW) ? 0.12 : 0.72);
        if (matId == MAT_SKIN || matId == MAT_HAT_FUR || matId == MAT_SCARF) {
            lin += vec3(0.22, 0.38, 0.24) * fresnel * 0.45 * ao;
        }

        // 4. Warm golden Christmas star light from tree topper
        vec3 tVec = treeStarP - p;
        float tDist2 = dot(tVec, tVec);
        vec3 tDir = tVec / max(sqrt(tDist2), 1e-4);
        float tAtten = 1.0 / (1.0 + 1.8 * tDist2);
        lin += vec3(0.95, 0.68, 0.18) * max(dot(N, tDir), 0.0) * tAtten;

        // 5. Dynamic flying golden holiday spark point light
        vec3 fVec = sparkPos - p;
        float fDist2 = dot(fVec, fVec);
        vec3 fDir = fVec / max(sqrt(fDist2), 1e-4);
        float fAtten = 1.0 / (1.0 + 3.8 * fDist2);
        lin += vec3(1.30, 0.92, 0.30) * max(dot(N, fDir), 0.0) * fAtten;

        col = albedo * lin;

        // Emissive glow on tree star & colorful tree lights
        if (matId == MAT_STAR) {
            col += vec3(1.35, 0.95, 0.22);
        } else if (matId == MAT_ORNAMENT) {
            col += albedo * 0.85;
        }

        // Specular highlights
        vec3 H_moon = normalize(moonDir + V);
        col += vec3(0.95, 0.98, 1.08) * pow(max(dot(N, H_moon), 0.0), specPow) * specStr * shadow;

        vec3 H_fly = normalize(fDir + V);
        col += vec3(1.20, 0.88, 0.30) * pow(max(dot(N, H_fly), 0.0), specPow) * specStr * fAtten * 1.4;

        // Sparkling ice crystals in snow
        if (matId == MAT_SNOW && hitT < 12.0) {
            vec2 sCell = floor(p.xz * 55.0);
            float sr = hash21(sCell);
            if (sr > 0.87) {
                vec3 randN = normalize(vec3(hash21(sCell + 1.7) - 0.5, 1.2, hash21(sCell + 9.2) - 0.5));
                float glint = pow(max(dot(randN, H_moon), 0.0), 42.0) * shadow;
                float glintFly = pow(max(dot(randN, H_fly), 0.0), 36.0) * fAtten;
                col += (vec3(0.9, 0.98, 1.2) * glint + vec3(1.2, 0.9, 0.4) * glintFly) * 1.8 * (1.0 - smoothstep(4.0, 12.0, hitT));
            }
        }

        // Dual studio catchlights & wet cornea sheen on glossy eyes
        if (matId == MAT_EYE) {
            vec3 catchDir = normalize(vec3(-0.35, 0.55, 0.76));
            float catchSpec = smoothstep(0.986, 0.996, dot(reflect(-V, N), catchDir));
            col += vec3(1.25, 1.28, 1.35) * catchSpec;
            col += vec3(0.20, 0.32, 0.48) * fresnel;
        }

        // Frosty twilight horizon fog
        float fog = 1.0 - exp(-0.0022 * hitT * hitT);
        col = mix(col, skyCol, fog);
    }

    // Soft glowing halo around Christmas tree topper star
    float tStarProj = dot(treeStarP - ray_origin, ray_direction);
    if (tStarProj > 0.0 && tStarProj < hitT + 0.05) {
        vec3 ptS = ray_origin + clamp(tStarProj, 0.0, hitT) * ray_direction;
        float dStarRay = length(ptS - treeStarP);
        float starHalo = 0.0012 / (dStarRay * dStarRay + 0.0025) * smoothstep(0.45, 0.0, dStarRay);
        col += vec3(0.95, 0.70, 0.18) * starHalo;
    }

    // Flying Golden Holiday Spark & Magical Aura
    float tProj = dot(sparkPos - ray_origin, ray_direction);
    if (tProj > 0.0 && tProj < hitT + 0.02) {
        vec3 closestPt = ray_origin + clamp(tProj, 0.0, hitT) * ray_direction;
        float dRay = length(closestPt - sparkPos);
        float pulse = 0.85 + 0.15 * sin(iTime * 7.0);
        float core = smoothstep(0.022, 0.006, dRay);
        float halo = 0.00085 / (dRay * dRay + 0.00045) * smoothstep(0.38, 0.0, dRay);
        col += vec3(1.7, 1.40, 0.55) * core * pulse;
        col += vec3(0.90, 0.62, 0.15) * halo * pulse;
    }

    // 3-layer drifting winter snowflakes
    vec2 snowUV = fragCoord / iResolution.y;
    float snow = 0.0;
    snow += fallingSnowLayer(snowUV, 7.0, 0.26, iTime) * 0.55;
    snow += fallingSnowLayer(snowUV + vec2(3.7, 1.2), 11.5, 0.20, iTime) * 0.38;
    snow += fallingSnowLayer(snowUV + vec2(8.1, 4.9), 17.0, 0.14, iTime) * 0.22;
    col += vec3(0.75, 0.85, 1.0) * snow;

    // ACES Filmic tone mapping, gamma correction & cozy vignette
    col = acesFilm(col);
    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));

    vec2 q = fragCoord / iResolution.xy;
    float vig = max(0.0, 16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y));
    col *= 0.82 + 0.18 * pow(vig, 0.18);

    fragColor = vec4(col, 1.0);
}