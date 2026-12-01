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

// Капсула от точки a до точки b радиуса r
float sdCapsule(vec3 p, vec3 a, vec3 b, float r)
{
    vec3 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// Цилиндр вдоль оси X
float sdCappedCylinderX(vec3 p, float h, float r)
{
    vec2 d = abs(vec2(length(p.yz), p.x)) - vec2(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

// Скругленный бокс
float sdRoundBox(vec3 p, vec3 b, float r)
{
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

// Скругленный конус
float sdRoundCone(vec3 p, float r1, float r2, float h)
{
    vec2 q = vec2(length(p.xz), p.y);
    float b = (r1 - r2) / h;
    float a = sqrt(1.0 - b * b);
    float k = dot(q, vec2(-b, a));
    if (k < 0.0) return length(q) - r1;
    if (k > a * h) return length(q - vec2(0.0, h)) - r2;
    return dot(q, vec2(a, b)) - r1;
}

// Плавное объединение
float opSmoothUnion(float d1, float d2, float k)
{
    float h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

// Плавное вычитание (d1 вычитается из d2)
float opSmoothSubtraction(float d1, float d2, float k)
{
    float h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    return mix(d2, -d1, h) + k * h * (1.0 - h);
}

mat2 rot2D(float a)
{
    float s = sin(a), c = cos(a);
    return mat2(c, -s, s, c);
}

// Кирпичная стена (вернул темный цвет)
vec4 sdWall(vec3 p)
{
    vec3 wallN = normalize(vec3(-0.76, 0.0, 0.65));
    float dPlane = dot(p - vec3(0.42, 0.0, -0.75), wallN);
    float d = max(dPlane, p.y - 2.25);

    float u = dot(p, vec3(0.65, 0.0, 0.76)) * 5.2;
    float v = p.y * 10.5;
    float row = floor(v);
    u += 0.5 * mod(row, 2.0);

    vec2 cell = floor(vec2(u, v));
    vec2 brickUV = fract(vec2(u, v));
    float mortar = step(0.07, brickUV.x) * step(0.11, brickUV.y);

    d += (1.0 - mortar) * 0.004;

    float hash = fract(sin(dot(cell, vec2(12.9898, 78.233))) * 43758.5453);
    
    vec3 brickCol = mix(vec3(0.12, 0.08, 0.06), vec3(0.20, 0.14, 0.10), hash);
    vec3 wetSheen = vec3(0.05, 0.02, 0.08) * (0.5 + 0.5 * sin(p.y * 20.0));
    brickCol += wetSheen;
    vec3 mortarCol = vec3(0.10, 0.08, 0.07);

    vec3 col = mix(mortarCol, brickCol, mortar);
    if (p.y > 2.15) {
        col = vec3(0.15, 0.14, 0.13);
    }

    return vec4(d, col);
}

const vec3 HOVER_POS = vec3(0.11, 0.115, -0.60);
const float HOVER_ROT = 0.863;

vec4 sdHoverboard(vec3 p)
{
    vec3 hp = p - HOVER_POS;
    hp.xz = rot2D(HOVER_ROT) * hp.xz;

    vec4 res = vec4(1e10, vec3(0.0));

    vec3 wheelP = vec3(abs(hp.x) - 0.31, hp.y, hp.z);
    float tireAng = atan(hp.z, hp.y);
    float treadGroove = smoothstep(0.55, 0.92, sin(tireAng * 42.0)) * 0.0014;
    float dTire = sdCappedCylinderX(wheelP, 0.042, 0.115 - treadGroove);
    float treadShade = 0.78 + 0.22 * cos(tireAng * 42.0);
    res = vec4(dTire, vec3(0.07, 0.07, 0.08) * treadShade);

    vec3 rimP = vec3(abs(hp.x) - 0.345, hp.y, hp.z);
    float dRim = sdCappedCylinderX(rimP, 0.012, 0.075);
    if (dRim < res.x) {
        float ang = atan(hp.z, hp.y);
        float spokes = step(0.15, sin(ang * 3.0));
        vec3 rimCol = mix(vec3(0.18, 0.18, 0.21), vec3(0.86, 0.88, 0.92), spokes);
        res = vec4(dRim, rimCol);
    }

    float dCenter = sdCappedCylinderX(hp, 0.05, 0.042);
    vec3 padP = vec3(abs(hp.x) - 0.155, hp.y - 0.005, hp.z);
    float dPad = sdRoundBox(padP, vec3(0.095, 0.025, 0.085), 0.018);

    vec3 fenderP = vec3(abs(hp.x) - 0.285, hp.y - 0.005, hp.z);
    float dFender = sdCappedCylinderX(fenderP, 0.048, 0.123);
    dFender = max(dFender, -hp.y - 0.01);

    float dShell = opSmoothUnion(dCenter, dPad, 0.02);
    dShell = opSmoothUnion(dShell, dFender, 0.018);

    if (dShell < res.x) {
        float camo = sin(hp.x * 38.0 + sin(hp.z * 32.0) * 1.5) * cos(hp.y * 35.0 + hp.z * 25.0);
        vec3 shellCol = (camo > 0.05) ? vec3(0.95, 0.40, 0.63) : vec3(0.95, 0.92, 0.94);
        res = vec4(dShell, shellCol);
    }

    vec3 gripP = vec3(abs(hp.x) - 0.155, hp.y - 0.036, hp.z);
    float dGrip = sdRoundBox(gripP, vec3(0.072, 0.006, 0.068), 0.005);
    if (dGrip < res.x) {
        res = vec4(dGrip, vec3(0.06, 0.06, 0.07));
    }

    vec3 ledP = vec3(abs(hp.x) - 0.155, hp.y + 0.002, hp.z - 0.098);
    float dLed = sdRoundBox(ledP, vec3(0.038, 0.012, 0.008), 0.005);
    if (dLed < res.x) {
        res = vec4(dLed, vec3(0.88, 0.42, 1.0) * 1.85);
    }

    return res;
}

vec3 getMonsterLocal(vec3 p)
{
    vec3 bp = p - vec3(0.17, 0.56, -0.65);
    bp.xz = rot2D(0.863) * bp.xz;
    return bp;
}

vec3 getHeadLocal(vec3 bp)
{
    vec3 hp = bp - vec3(0.0, 0.48, 0.02);
    hp.xz = rot2D(-0.48) * hp.xz;
    return hp;
}

bool isNikeSwoosh(vec2 q)
{
    vec2 a = vec2(0.018, -0.004);
    vec2 b = vec2(-0.042, 0.023);
    vec2 ba = b - a;
    float t = clamp(dot(q - a, ba) / dot(ba, ba), 0.0, 1.0);
    vec2 p1 = a + ba * t - vec2(0.0, 0.011 * t * (1.0 - t));
    float r1 = mix(0.0065, 0.0012, t);
    if (length(q - p1) < r1) return true;

    vec2 c = vec2(0.036, 0.013);
    vec2 ca = c - a;
    float s = clamp(dot(q - a, ca) / dot(ca, ca), 0.0, 1.0);
    vec2 p2 = a + ca * s + vec2(0.004 * s * (1.0 - s), -0.005 * s * (1.0 - s));
    float r2 = mix(0.0065, 0.0018, s);
    if (length(q - p2) < r2) return true;

    return false;
}

vec4 sdSneaker(vec3 sp)
{
    float dSole = sdCapsule(vec3(sp.x, (sp.y + 0.023) * 2.2, sp.z),
                            vec3(0.0, 0.0, -0.022), vec3(0.0, 0.0, 0.082), 0.036) / 2.2;
    float dHeel = sdCapsule(sp, vec3(0.0, 0.010, -0.020), vec3(0.0, 0.014, 0.018), 0.033);
    float dToe = sdCapsule(vec3(sp.x, (sp.y + 0.004) * 1.45, sp.z),
                           vec3(0.0, 0.015, 0.018), vec3(0.0, -0.010, 0.084), 0.032) / 1.45;
    float dTongue = sdCapsule(sp, vec3(0.0, 0.022, 0.018), vec3(0.0, 0.038, 0.008), 0.022);
    float dCollar = sdCapsule(sp, vec3(0.0, 0.018, -0.022), vec3(0.0, 0.034, -0.024), 0.027);

    float dUpper = opSmoothUnion(dHeel, dToe, 0.016);
    dUpper = opSmoothUnion(dUpper, dTongue, 0.010);
    dUpper = opSmoothUnion(dUpper, dCollar, 0.010);

    float dShoe = opSmoothUnion(dUpper, dSole, 0.004);
    dShoe = max(dShoe, -(sp.y + 0.034));

    float stitchLine = abs(sp.y + 0.0135);
    float stitchDash = step(0.35, sin(sp.z * 420.0 + sp.x * 260.0));
    if (stitchLine < 0.0012 && sp.y > -0.028) {
        dShoe -= stitchDash * 0.0005;
    }

    vec3 col = vec3(0.07, 0.07, 0.085);

    if (sp.y < -0.029) {
        col = vec3(0.05, 0.05, 0.06);
    } else if (sp.y < -0.012) {
        col = vec3(0.95, 0.95, 0.96);
        if (abs(sp.y + 0.0135) < 0.0014 && stitchDash > 0.5) {
            col = vec3(0.68, 0.68, 0.72);
        }
    } else if (sp.y > 0.007 && abs(sp.x) < 0.018 && sp.z > 0.014 && sp.z < 0.066) {
        float lace = step(0.25, sin(sp.z * 340.0));
        col = mix(vec3(0.11, 0.11, 0.13), vec3(0.96, 0.96, 0.96), lace);
    } else if (abs(sp.x) > 0.026 && isNikeSwoosh(vec2(sp.z, sp.y))) {
        col = vec3(0.97, 0.97, 0.98);
    } else if (sp.z < -0.048 && sp.y > 0.014 && sp.y < 0.028 && abs(sp.x) < 0.018) {
        col = vec3(0.94, 0.94, 0.95);
    } else {
        float scuff = smoothstep(0.72, 0.96, sin(sp.x * 240.0 + sp.z * 190.0) * cos(sp.y * 220.0));
        col = mix(col, vec3(0.16, 0.16, 0.19), scuff * 0.45);
    }

    return vec4(dShoe, col);
}

float sdSeg2D(vec2 p, vec2 a, vec2 b)
{
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

float sdArc2D(vec2 p, vec2 center, float r, float startAng, float endAng)
{
    vec2 q = p - center;
    float ang = atan(q.y, q.x);
    float mid = 0.5 * (startAng + endAng);
    float halfSpan = 0.5 * abs(endAng - startAng);
    float diff = mod(ang - mid + 3.14159265, 6.2831853) - 3.14159265;
    if (abs(diff) <= halfSpan) {
        return abs(length(q) - r);
    }
    vec2 p1 = center + r * vec2(cos(startAng), sin(startAng));
    vec2 p2 = center + r * vec2(cos(endAng), sin(endAng));
    return min(length(p - p1), length(p - p2));
}

float sdYandexEdaText(vec2 q)
{
    float d = 1e9;
    float t = 0.022;

    d = min(d, sdSeg2D(q, vec2(-0.82, 0.05), vec2(-0.82, 0.23)));
    d = min(d, sdSeg2D(q, vec2(-0.82, 0.23), vec2(-0.74, 0.23)));
    d = min(d, sdSeg2D(q, vec2(-0.74, 0.23), vec2(-0.74, 0.05)));
    d = min(d, sdSeg2D(q, vec2(-0.82, 0.145), vec2(-0.74, 0.145)));
    d = min(d, sdSeg2D(q, vec2(-0.82, 0.145), vec2(-0.74, 0.05)));

    d = min(d, sdSeg2D(q, vec2(-0.69, 0.05), vec2(-0.69, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.62, 0.05), vec2(-0.62, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.69, 0.12), vec2(-0.62, 0.12)));

    d = min(d, sdSeg2D(q, vec2(-0.58, 0.05), vec2(-0.49, 0.05)));
    d = min(d, sdSeg2D(q, vec2(-0.56, 0.05), vec2(-0.55, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.51, 0.05), vec2(-0.51, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.55, 0.19), vec2(-0.51, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.58, 0.05), vec2(-0.58, 0.015)));
    d = min(d, sdSeg2D(q, vec2(-0.49, 0.05), vec2(-0.49, 0.015)));

    d = min(d, sdSeg2D(q, vec2(-0.38, 0.12), vec2(-0.44, 0.12)));
    d = min(d, sdSeg2D(q, vec2(-0.44, 0.12), vec2(-0.44, 0.05)));
    d = min(d, sdSeg2D(q, vec2(-0.44, 0.05), vec2(-0.38, 0.05)));
    d = min(d, sdSeg2D(q, vec2(-0.44, 0.19), vec2(-0.38, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.44, 0.19), vec2(-0.44, 0.12)));

    d = min(d, sdSeg2D(q, vec2(-0.33, 0.05), vec2(-0.33, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.33, 0.12), vec2(-0.265, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.315, 0.12), vec2(-0.265, 0.05)));

    d = min(d, sdSeg2D(q, vec2(-0.16, 0.19), vec2(-0.22, 0.19)));
    d = min(d, sdSeg2D(q, vec2(-0.22, 0.19), vec2(-0.22, 0.05)));
    d = min(d, sdSeg2D(q, vec2(-0.22, 0.05), vec2(-0.16, 0.05)));

    d = min(d, sdSeg2D(q, vec2(-0.75, 0.00), vec2(-0.82, 0.00)));
    d = min(d, sdSeg2D(q, vec2(-0.82, 0.00), vec2(-0.82, -0.18)));
    d = min(d, sdSeg2D(q, vec2(-0.82, -0.18), vec2(-0.75, -0.18)));
    d = min(d, sdSeg2D(q, vec2(-0.82, -0.09), vec2(-0.76, -0.09)));

    d = min(d, sdSeg2D(q, vec2(-0.72, -0.18), vec2(-0.63, -0.18)));
    d = min(d, sdSeg2D(q, vec2(-0.70, -0.18), vec2(-0.69, -0.04)));
    d = min(d, sdSeg2D(q, vec2(-0.65, -0.04), vec2(-0.65, -0.18)));
    d = min(d, sdSeg2D(q, vec2(-0.69, -0.04), vec2(-0.65, -0.04)));
    d = min(d, sdSeg2D(q, vec2(-0.72, -0.18), vec2(-0.72, -0.215)));
    d = min(d, sdSeg2D(q, vec2(-0.63, -0.18), vec2(-0.63, -0.215)));

    d = min(d, sdSeg2D(q, vec2(-0.52, -0.04), vec2(-0.58, -0.04)));
    d = min(d, sdSeg2D(q, vec2(-0.52, -0.04), vec2(-0.52, -0.18)));
    d = min(d, sdSeg2D(q, vec2(-0.58, -0.11), vec2(-0.52, -0.11)));
    d = min(d, sdSeg2D(q, vec2(-0.58, -0.11), vec2(-0.58, -0.18)));
    d = min(d, sdSeg2D(q, vec2(-0.58, -0.18), vec2(-0.52, -0.18)));

    return d - t;
}

float sdDeliverySubtext(vec2 q)
{
    float d = 1e9;
    float t = 0.011;
    for (int i = 0; i < 10; ++i) {
        float x = -0.80 + float(i) * 0.052;
        d = min(d, sdSeg2D(q, vec2(x, -0.42), vec2(x, -0.49)));
        d = min(d, sdSeg2D(q, vec2(x, -0.455), vec2(x + 0.028, -0.455)));
    }
    for (int i = 0; i < 9; ++i) {
        float x = -0.80 + float(i) * 0.055;
        d = min(d, sdSeg2D(q, vec2(x, -0.54), vec2(x, -0.61)));
        d = min(d, sdSeg2D(q, vec2(x, -0.61), vec2(x + 0.032, -0.61)));
    }
    return d - t;
}

vec4 sdBackpack(vec3 bp)
{
    vec3 pk = bp - vec3(0.01, 0.21, -0.205);

    float dBox = sdRoundBox(pk, vec3(0.135, 0.165, 0.095), 0.012);

    float dLidTop  = sdRoundBox(pk - vec3(0.0, 0.162, 0.004), vec3(0.142, 0.018, 0.105), 0.010);
    float dLidFlap = sdRoundBox(pk - vec3(0.0, 0.118, 0.102), vec3(0.132, 0.042, 0.012), 0.008);
    float dLidBack = sdRoundBox(pk - vec3(0.0, 0.125, -0.100), vec3(0.132, 0.035, 0.010), 0.008);
    float dLid = opSmoothUnion(dLidTop, dLidFlap, 0.010);
    dLid = opSmoothUnion(dLid, dLidBack, 0.010);

    float dPack = opSmoothUnion(dBox, dLid, 0.008);

    vec3 sp = vec3(abs(bp.x), bp.y, bp.z);
    vec3 p0 = vec3(0.105, 0.285, -0.115);
    vec3 p1 = vec3(0.138, 0.275,  0.030);
    vec3 p2 = vec3(0.135, 0.210,  0.088);
    vec3 p3 = vec3(0.155, 0.145,  0.045);
    vec3 p4 = vec3(0.155, 0.100, -0.045);
    vec3 p5 = vec3(0.115, 0.100, -0.125);

    float rStrap = 0.015;
    float dStraps = sdCapsule(sp, p0, p1, rStrap);
    dStraps = opSmoothUnion(dStraps, sdCapsule(sp, p1, p2, rStrap), 0.010);
    dStraps = opSmoothUnion(dStraps, sdCapsule(sp, p2, p3, rStrap), 0.010);
    dStraps = opSmoothUnion(dStraps, sdCapsule(sp, p3, p4, rStrap), 0.010);
    dStraps = opSmoothUnion(dStraps, sdCapsule(sp, p4, p5, rStrap), 0.010);

    float d = min(dPack, dStraps);

    vec3 yellowCol = vec3(0.99, 0.84, 0.04);
    vec3 darkCol   = vec3(0.07, 0.07, 0.08);
    vec3 silverCol = vec3(0.75, 0.77, 0.79);
    vec3 col = yellowCol;

    if (dPack < dStraps && pk.y < -0.142 && pk.y > -0.168) {
        col = darkCol;
    }

    if (dPack < dStraps && abs(pk.y - 0.072) < 0.008 && pk.z > 0.098 && abs(pk.x) < 0.075) {
        col = silverCol;
    }

    if (dPack < dStraps && pk.x > 0.132 && pk.y < 0.115 && pk.y > -0.140) {
        vec2 uvFace = vec2(pk.z / 0.095, pk.y / 0.165);

        float dText = sdYandexEdaText(uvFace + vec2(0.12, 0.36));

        vec2 spiralC = vec2(-0.18, -0.35);
        float dSpiral = min(
            sdArc2D(uvFace, spiralC, 0.22, -0.5, 3.2),
            sdArc2D(uvFace, spiralC, 0.42,  0.1, 3.5)
        );
        dSpiral = min(dSpiral, sdArc2D(uvFace, spiralC, 0.62, 0.7, 3.8));
        dSpiral -= 0.065;

        float dSub = sdDeliverySubtext(uvFace + vec2(0.05, 0.10));

        if (min(min(dText, dSpiral), dSub) < 0.0) {
            col = darkCol;
        }
    }

    if (dStraps <= dPack && abs(sp.y - 0.20) < 0.010 && sp.z > 0.06) {
        col = vec3(0.14, 0.14, 0.16);
    }

    return vec4(d, col);
}

struct SmokeAnim {
    float blink;
    float inhale;
    float exhale;
};

SmokeAnim getAnimState(float timeSec)
{
    SmokeAnim a;

    float blinkCycle = mod(timeSec, 3.7);
    float bUp   = smoothstep(0.00, 0.08, blinkCycle);
    float bDown = 1.0 - smoothstep(0.10, 0.20, blinkCycle);
    a.blink = clamp(bUp * bDown, 0.0, 1.0);

    float cycle = mod(timeSec, 6.0) / 6.0;

    float toMouth   = smoothstep(0.04, 0.22, cycle);
    float fromMouth = 1.0 - smoothstep(0.32, 0.46, cycle);
    a.inhale = clamp(toMouth * fromMouth, 0.0, 1.0);

    a.exhale = clamp((cycle - 0.44) / 0.56, 0.0, 1.0);

    return a;
}

float smokeNoise(vec3 x)
{
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = fract(sin(dot(i + vec3(0.0, 0.0, 0.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float n100 = fract(sin(dot(i + vec3(1.0, 0.0, 0.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float n010 = fract(sin(dot(i + vec3(0.0, 1.0, 0.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float n110 = fract(sin(dot(i + vec3(1.0, 1.0, 0.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float n001 = fract(sin(dot(i + vec3(0.0, 0.0, 1.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float n101 = fract(sin(dot(i + vec3(1.0, 0.0, 1.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float n011 = fract(sin(dot(i + vec3(0.0, 1.0, 1.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float n111 = fract(sin(dot(i + vec3(1.0, 1.0, 1.0), vec3(127.1, 311.7, 74.7))) * 43758.5453);

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);

    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);

    return mix(nxy0, nxy1, f.z);
}

vec4 sdFace(vec3 bp)
{
    SmokeAnim anim = getAnimState(iTime);

    vec3 fp = getHeadLocal(bp) - vec3(0.0, -0.005, 0.008);
    fp.yz = rot2D(-0.08) * fp.yz;

    float dHead = sdSphere(fp * vec3(1.02, 0.96, 1.0), 0.150);

    float inh = smoothstep(0.25, 1.0, anim.inhale);
    float mouthHalfW = mix(0.046, 0.009, inh);
    float mouthRad   = mix(0.010, 0.0085, inh);
    vec3 mp = fp - vec3(0.0, -0.064, 0.138 + 0.006 * inh);
    float frownY = mp.y + mix(2.2, 0.5, inh) * mp.x * mp.x - 0.006 * (1.0 - inh) * mp.x;
    float dMouth = length(vec3(max(abs(mp.x) - mouthHalfW, 0.0), frownY, mp.z)) - mouthRad;
    float dHeadWithMouth = opSmoothSubtraction(dMouth, dHead, 0.004);

    vec3 headCol = vec3(0.05, 0.85, 0.12);
    if (dMouth < 0.007) {
        headCol = vec3(0.04, 0.16, 0.05);
    }
    vec4 res = vec4(dHeadWithMouth, headCol);

    vec3 eyePos = vec3(0.0, 0.025, 0.085);
    float eyeR  = 0.082;
    vec3 epBase = fp - eyePos;

    float dEye = sdSphere(epBase, eyeR);
    if (dEye < res.x) {
        vec3 dir = normalize(epBase);
        float r = length(dir.xy - vec2(0.09, -0.05));
        vec3 eyeCol = vec3(0.95, 0.95, 0.95);
        if (r < 0.56) eyeCol = vec3(0.0, 0.80, 1.0);
        if (r < 0.30) eyeCol = vec3(0.02, 0.02, 0.02);
        res = vec4(dEye, eyeCol);
    }

    float b = clamp(anim.blink, 0.0, 1.0);
    vec3 lidP = epBase;
    lidP.yz = rot2D(b * 1.25) * lidP.yz;

    float lidR = mix(eyeR + 0.011, eyeR + 0.015, b);
    float dLidSphere = sdSphere(lidP, lidR);

    float cutY = mix(0.014, -0.12, b);
    float browSlope = 0.10 * (1.0 - b) * abs(lidP.x);
    float dLid = max(dLidSphere, -(lidP.y - cutY + browSlope));

    float dLidFinal = mix(opSmoothUnion(dHeadWithMouth, dLid, 0.008), dLid, b);
    if (dLidFinal < res.x - 1e-5) {
        res = vec4(dLidFinal, vec3(0.05, 0.85, 0.12));
    }

    return res;
}

vec4 sdIqosAndSmoke(vec3 bp)
{
    SmokeAnim anim = getAnimState(iTime);

    vec3 posRelax = vec3(-0.095, 0.338, 0.246);
    vec3 posMouth = vec3(-0.052, 0.379, 0.174);
    vec3 devPos   = mix(posRelax, posMouth, anim.inhale);

    vec3 ip = bp - devPos;
    ip.xy = rot2D(mix(-0.22, -0.42, anim.inhale)) * ip.xy;
    ip.yz = rot2D(mix(-0.18, -0.32, anim.inhale)) * ip.yz;

    float dBody  = sdRoundBox(ip, vec3(0.010, 0.025, 0.013), 0.004);
    float dTop   = sdRoundBox(ip - vec3(0.0, 0.025, 0.0), vec3(0.009, 0.0045, 0.011), 0.002);
    float dStick = sdCapsule(ip, vec3(0.0, 0.028, 0.0), vec3(0.0, 0.052, 0.0), 0.0045);

    float dDev = opSmoothUnion(dBody, dTop, 0.002);
    dDev = min(dDev, dStick);

    vec3 col = vec3(0.92, 0.92, 0.94);
    if (ip.y > 0.029) {
        col = vec3(0.97, 0.95, 0.90);
    } else if (abs(ip.y - 0.010) < 0.0025 && ip.z > 0.009) {
        col = vec3(0.25, 0.85, 0.95) * 1.4;
    } else if (abs(ip.y + 0.005) < 0.011 && ip.z > 0.010) {
        col = vec3(0.14, 0.14, 0.16);
    }

    vec4 res = vec4(dDev, col);

    if (anim.exhale > 0.001) {
        float ex = anim.exhale;
        vec3 mouthOrigin = vec3(0.005, 0.415, 0.155);

        float n1 = smokeNoise(bp * 24.0 - vec3(0.0, iTime * 2.8, 0.0));
        float n2 = smokeNoise(bp * 48.0 + vec3(iTime * 1.4, -iTime * 3.5, 0.7));
        vec3 warp = (vec3(n1, n2, 0.5 * (n1 + n2)) - 0.5) * (0.014 + 0.024 * ex);

        vec3 tipPos = mouthOrigin + vec3(
            0.065 * ex + 0.018 * sin(iTime * 3.0),
            0.220 * ex + 0.050 * ex * ex,
            0.095 * ex + 0.015 * cos(iTime * 2.4)
        );
        vec3 midPos = mix(mouthOrigin, tipPos, 0.52) + vec3(0.012 * cos(iTime * 2.6), 0.0, 0.010);

        float dSeg1 = sdCapsule(bp + warp, mouthOrigin, midPos, mix(0.004, 0.015, ex));
        float dSeg2 = sdCapsule(bp + warp, midPos, tipPos, mix(0.006, 0.024, ex));
        float dPuff = length(bp + warp - tipPos) - mix(0.010, 0.045, ex) * (1.0 - 0.35 * smoothstep(0.75, 1.0, ex));

        float dSmoke = opSmoothUnion(dSeg1, dSeg2, 0.014);
        dSmoke = opSmoothUnion(dSmoke, dPuff, 0.018);

        float fadeOut = 1.0 - smoothstep(0.85, 1.0, ex);
        if (dSmoke < res.x && fadeOut > 0.05) {
            vec3 smokeCol = mix(vec3(0.80, 0.82, 0.86), vec3(0.91, 0.92, 0.94), ex);
            smokeCol += vec3(0.28, 0.12, 0.52) * (1.0 - ex) * 0.75;
            res = vec4(dSmoke, smokeCol);
        }
    }

    return res;
}

vec4 sdWatch(vec3 bp, vec3 wristCenter, vec3 armDir)
{
    vec3 yAxis = normalize(armDir);
    vec3 viewAim = normalize(vec3(0.15, 0.42, 0.89));
    vec3 xAxis = normalize(cross(yAxis, viewAim));
    vec3 zAxis = normalize(cross(xAxis, yAxis));

    vec3 wp = bp - wristCenter;
    vec3 lp = vec3(dot(wp, xAxis), dot(wp, yAxis), dot(wp, zAxis));

    float strapR = length(lp.xz);
    float dStrap = max(abs(strapR - 0.0285) - 0.0024, abs(lp.y) - 0.008);

    vec3 casePos = lp - vec3(0.0, 0.0, 0.032);
    float rXY = length(casePos.xy);
    float angle = atan(casePos.y, casePos.x);

    float bezelRipple = 0.00055 * cos(angle * 36.0) * smoothstep(0.0135, 0.0185, rXY);
    float dCase = max(rXY - 0.0205 - bezelRipple, abs(casePos.z) - 0.0055) - 0.0012;

    vec3 dialPos = casePos - vec3(0.0, 0.0, 0.0056);
    float rad = length(dialPos.xy);
    float dDial = max(rad - 0.0148, abs(dialPos.z) - 0.0012);

    float dWatch = min(dStrap, min(dCase, dDial));

    vec3 goldCol  = vec3(0.86, 0.69, 0.26);
    vec3 steelCol = vec3(0.24, 0.26, 0.30);

    vec3 col = steelCol;
    if (dDial <= dWatch + 1e-5) {
        vec3 dialCol = mix(vec3(0.03, 0.34, 0.20), vec3(0.015, 0.18, 0.11), smoothstep(0.0, 0.0148, rad));

        float hourAngle = mod(angle + 3.14159265 + 0.261799, 0.52359878) - 0.261799;
        float isMarkerRing = step(0.0102, rad) * step(rad, 0.0132);
        float isMarkerTick = step(abs(hourAngle), 0.055);
        float isDateWindow = step(length(dialPos.xy - vec2(0.0098, 0.0)), 0.0028);

        if (isDateWindow > 0.5) {
            dialCol = vec3(0.95, 0.96, 0.97);
            vec2 dp = dialPos.xy - vec2(0.0098, 0.0);
            if (abs(dp.x) < 0.0012 && abs(dp.y) < 0.0016) {
                dialCol = vec3(0.08, 0.08, 0.10);
            }
        } else if (isMarkerRing * isMarkerTick > 0.5) {
            dialCol = goldCol * 1.15;
        }

        vec2 crownPos = dialPos.xy - vec2(0.0, 0.0082);
        if (length(crownPos) < 0.0023 && abs(crownPos.x) < 0.0022 && crownPos.y > -0.0012 && crownPos.y < 0.0018) {
            dialCol = goldCol * 1.25;
        }

        float hHand = (abs(dialPos.x * 0.75 - dialPos.y * 0.66) < 0.0011 &&
                       dot(dialPos.xy, normalize(vec2(0.66, 0.75))) > 0.0 &&
                       rad < 0.0085) ? 1.0 : 0.0;
        float mHand = (abs(dialPos.x * 0.55 + dialPos.y * 0.83) < 0.0010 &&
                       dot(dialPos.xy, normalize(vec2(0.83, -0.55))) > 0.0 &&
                       rad < 0.0115) ? 1.0 : 0.0;
        float centerCap = step(rad, 0.0020);

        float handMask = clamp(hHand + mHand + centerCap, 0.0, 1.0);
        dialCol = mix(dialCol, goldCol * 1.2, handMask);

        col = dialCol;
    } else if (dCase <= dWatch + 1e-5) {
        float facet = 0.88 + 0.22 * cos(angle * 36.0);
        col = goldCol * facet;
    }

    return vec4(dWatch, col);
}

vec4 sdClothes(vec3 bp)
{
    SmokeAnim anim = getAnimState(iTime);

    float thighL = sdCapsule(bp, vec3(-0.065, 0.02, 0.00), vec3(-0.11, -0.17, 0.06), 0.048);
    float shinL  = sdCapsule(bp, vec3(-0.11, -0.17, 0.06), vec3(-0.15, -0.295, 0.05), 0.039);
    float cuffL  = sdCapsule(bp, vec3(-0.148, -0.285, 0.05), vec3(-0.152, -0.302, 0.05), 0.042);
    float legL   = opSmoothUnion(thighL, shinL, 0.020);
    legL = opSmoothUnion(legL, cuffL, 0.005);

    vec3 kneeR     = vec3(0.09, -0.155, 0.015);
    float thighR   = sdCapsule(bp, vec3(0.065, 0.01, -0.01), kneeR, 0.045);
    float shinR    = sdCapsule(bp, kneeR, vec3(0.10, -0.215, -0.175), 0.038);
    float kneeCapR = sdSphere(bp - (kneeR + vec3(0.0, 0.0, 0.008)), 0.041);
    float cuffR    = sdCapsule(bp, vec3(0.095, -0.200, -0.155), vec3(0.102, -0.215, -0.180), 0.042);

    float legR = opSmoothUnion(thighR, shinR, 0.012);
    legR = opSmoothUnion(legR, kneeCapR, 0.008);
    legR = opSmoothUnion(legR, cuffR, 0.005);

    float dJeans = opSmoothUnion(legL, legR, 0.032);

    float weave = 0.5 + 0.5 * sin((bp.x + bp.y) * 180.0) * sin((bp.z - bp.y) * 180.0);
    float kneeFade = smoothstep(0.11, 0.02, length(bp - (kneeR + vec3(0.0, 0.0, 0.03))));
    vec3 denimCol = mix(vec3(0.13, 0.26, 0.48), vec3(0.20, 0.36, 0.60), weave * 0.35 + kneeFade * 0.45);
    vec4 res = vec4(dJeans, denimCol);

    float dTorso = sdRoundCone(bp - vec3(0.0, 0.035, -0.01), 0.162, 0.152, 0.295);
    float bulgeF = sdSphere(bp - vec3(0.075, 0.075, 0.105), 0.052);
    float dHoodie = opSmoothUnion(dTorso, bulgeF, 0.035);

    vec3 shF   = vec3( 0.145, 0.275, -0.010);
    vec3 elF   = vec3( 0.215, 0.175,  0.025);
    vec3 pockF = vec3( 0.100, 0.078,  0.095);
    vec3 cF0   = mix(elF, pockF, 0.25);
    vec3 cF1   = mix(elF, pockF, 0.38);

    float armF = opSmoothUnion(sdCapsule(bp, shF, elF, 0.044), sdCapsule(bp, elF, cF1, 0.037), 0.014);
    armF = opSmoothUnion(armF, sdCapsule(bp, cF0, cF1, 0.042), 0.007);
    float lipF = sdCapsule(bp, vec3(0.130, 0.132, 0.092), vec3(0.146, 0.068, 0.072), 0.012);

    vec3 shB = vec3(-0.145, 0.270, -0.010);

    vec3 elRelax = vec3(-0.295, 0.215,  0.145);
    vec3 wrRelax = vec3(-0.125, 0.312,  0.228);

    vec3 elMouth = vec3(-0.265, 0.245,  0.135);
    vec3 wrMouth = vec3(-0.076, 0.365,  0.165);

    vec3 elB = mix(elRelax, elMouth, anim.inhale);
    vec3 wrB = mix(wrRelax, wrMouth, anim.inhale);

    vec3 cB0 = mix(elB, wrB, 0.58);
    vec3 cB1 = mix(elB, wrB, 0.72);

    float armB = opSmoothUnion(sdCapsule(bp, shB, elB, 0.043), sdCapsule(bp, elB, cB1, 0.036), 0.014);
    armB = opSmoothUnion(armB, sdCapsule(bp, cB0, cB1, 0.040), 0.007);

    vec3 hp = getHeadLocal(bp);
    float dHoodOuter = sdSphere((hp - vec3(0.0, 0.015, -0.01)) * vec3(0.95, 0.90, 0.90), 0.238);
    float dHoodCut   = sdSphere(hp - vec3(0.0, -0.012, 0.175), 0.176);
    float dHood      = opSmoothSubtraction(dHoodCut, dHoodOuter, 0.026);

    float hoodShell = max(dHoodOuter, -dHoodCut);
    armB = max(armB, -hoodShell);

    dHoodie = opSmoothUnion(dHoodie, armF, 0.008);
    dHoodie = opSmoothUnion(dHoodie, lipF, 0.010);
    dHoodie = opSmoothUnion(dHoodie, armB, 0.008);
    dHoodie = opSmoothUnion(dHoodie, dHood, 0.005);

    if (dHoodie < res.x) {
        vec3 hoodieCol = vec3(0.09, 0.09, 0.11);
        bool isZipLine   = abs(bp.x) < 0.0035 && bp.y > -0.02 && bp.y < 0.282;
        bool isZipSlider = abs(bp.x) < 0.0060 && abs(bp.y - 0.275) < 0.007;
        if ((isZipLine || isZipSlider) && bp.z > 0.11) {
            hoodieCol = vec3(0.34, 0.34, 0.38);
        }
        res = vec4(dHoodie, hoodieCol);
    }

    vec3 handTipRelax = vec3(-0.102, 0.326, 0.240);
    vec3 handTipMouth = vec3(-0.065, 0.345, 0.130);
    vec3 handTipB     = mix(handTipRelax, handTipMouth, anim.inhale);

    float dBareF = sdCapsule(bp, mix(elF, pockF, 0.32), pockF, 0.029);
    float dBareB = sdCapsule(bp, mix(elB, wrB, 0.67), handTipB, 0.027);
    float dBare  = min(dBareF, dBareB);
    if (dBare < res.x) {
        res = vec4(dBare, vec3(0.05, 0.85, 0.12));
    }

    vec3 bareStartF = mix(elF, pockF, 0.32);
    vec3 watchPosF  = mix(bareStartF, pockF, 0.68);
    vec3 watchDirF  = pockF - bareStartF;
    vec4 watch = sdWatch(bp, watchPosF, watchDirF);
    if (watch.x < res.x) {
        res = watch;
    }

    float strL = sdCapsule(bp, vec3(-0.028, 0.275, 0.1455), vec3(-0.028, 0.175, 0.1495), 0.005);
    float strR = sdCapsule(bp, vec3( 0.028, 0.275, 0.1455), vec3( 0.028, 0.175, 0.1495), 0.005);
    float dStrings = min(strL, strR);
    if (dStrings < res.x) {
        res = vec4(dStrings, vec3(0.92, 0.92, 0.94));
    }

    float sockL = sdCapsule(bp, vec3(-0.15, -0.295, 0.05), vec3(-0.155, -0.360, 0.05), 0.028);
    float sockR = sdCapsule(bp, vec3( 0.10, -0.205, -0.175), vec3( 0.102, -0.248, -0.192), 0.028);
    float dSocks = min(sockL, sockR);
    if (dSocks < res.x) {
        res = vec4(dSocks, vec3(0.93, 0.93, 0.95));
    }

    vec3 spL = bp - vec3(-0.155, -0.369, 0.05);
    vec4 shoeL = sdSneaker(spL);
    if (shoeL.x < res.x) {
        res = shoeL;
    }

    vec3 spR = bp - vec3(0.102, -0.262, -0.195);
    spR.yz = rot2D(0.75) * spR.yz;
    spR.xz = rot2D(0.10) * spR.xz;
    vec4 shoeR = sdSneaker(spR);
    if (shoeR.x < res.x) {
        res = shoeR;
    }

    vec4 pack = sdBackpack(bp);
    if (pack.x < res.x) {
        res = pack;
    }

    return res;
}

vec4 sdMonster(vec3 p)
{
    vec3 bp = getMonsterLocal(p);

    vec4 res = sdClothes(bp);

    vec4 face = sdFace(bp);
    if (face.x < res.x) {
        res = face;
    }

    vec4 iqos = sdIqosAndSmoke(bp);
    if (iqos.x < res.x) {
        res = iqos;
    }

    return res;
}

// Уличный фонарь (ТЕПЕРЬ СТРОГО СВЕРХУ)
vec4 sdLamp(vec3 p)
{
    vec3 lampPos = vec3(0.1, 3.5, -0.6); // Смещен прямо над персонажем
    
    float dBulb = sdSphere(p - lampPos, 0.12);
    float dPole = sdCapsule(p, vec3(0.1, 3.5, -0.6), vec3(0.1, 4.0, -0.6), 0.03);
    
        if (dBulb < dPole) {
        return vec4(dBulb, vec3(28.0, 22.0, 14.0));
    } else {
        return vec4(dPole, vec3(0.1, 0.1, 0.1));
    }
}

// Функция для теней (ИСКЛЮЧАЕМ ЛАМПУ)
float sdShadow(vec3 p) {
    float d = sdMonster(p).x;
    d = min(d, sdHoverboard(p).x);
    d = min(d, sdWall(p).x);
    d = min(d, sdPlane(p));
    return d;
}

vec4 sdTotal(vec3 p)
{
    vec4 res = sdMonster(p);

    vec4 hover = sdHoverboard(p);
    if (hover.x < res.x) {
        res = hover;
    }

    vec4 wall = sdWall(p);
    if (wall.x < res.x) {
        res = wall;
    }
    
    vec4 lamp = sdLamp(p);
    if (lamp.x < res.x) {
        res = lamp;
    }

    // Мокрый асфальт: только мелкое зерно, без швов и трещин
    float grit = sin(p.x * 47.0 + p.z * 23.0) * sin(p.z * 41.0 - p.x * 19.0);
    float dist = p.y + grit * 0.00065;

    if (dist < res.x) {
        float grain = fract(sin(dot(floor(p.xz * 26.0), vec2(127.1, 311.7))) * 43758.5453);
        float fine = fract(sin(dot(floor(p.xz * 64.0 + 19.0), vec2(269.5, 183.3))) * 43758.5453);
        vec3 groundCol = mix(vec3(0.010, 0.010, 0.012), vec3(0.026, 0.025, 0.024), grain * 0.7 + fine * 0.3);
        res = vec4(dist, groundCol);
    }

    return res;
}

vec3 calcNormal(in vec3 p) {
    const float eps = 0.0001;
    const vec2 h = vec2(eps, 0.0);
    
    vec3 n = normalize(vec3(
        sdTotal(p + h.xyy).x - sdTotal(p - h.xyy).x,
        sdTotal(p + h.yxy).x - sdTotal(p - h.yxy).x,
        sdTotal(p + h.yyx).x - sdTotal(p - h.yyx).x
    ));
    
    return n;
}

vec4 raycast(vec3 ray_origin, vec3 ray_direction) {
    float EPS = 1e-3;
    float t = 0.0;
    for (int iter = 0; iter < 200; ++iter) {
        vec4 res = sdTotal(ray_origin + t * ray_direction);
        t += res.x;
        if (res.x < EPS) return vec4(t, res.yzw);
        if (t > 40.0) break;
    }
    return vec4(1e10, vec3(0.0));
}

float softShadow(vec3 ro, vec3 rd, float mint, float maxt, float k) {
    float res = 1.0;
    float t   = mint;
    for (int i = 0; i < 80; i++) {
        float h = sdShadow(ro + rd * t);
        if (h < 0.0004) return 0.0;
        res = min(res, k * h / t);
        t  += clamp(h, 0.008, 0.10);
        if (res < 0.003 || t > maxt) break;
    }
    return clamp(res, 0.0, 1.0);
}

float calcAO(vec3 p, vec3 n) {
    float occ = 0.0;
    float sca = 1.0;
    for (int i = 0; i < 5; i++) {
        float h = 0.01 + 0.12 * float(i) * 0.25;
        float d = sdTotal(p + h * n).x;
        occ += (h - d) * sca;
        sca *= 0.95;
    }
    return clamp(1.0 - 2.2 * occ, 0.0, 1.0);
}

vec3 acesFilm(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec2 projectToUV(vec3 worldPos, vec3 ro, vec3 right, vec3 up, vec3 forward, float fovScale)
{
    vec3 rel = worldPos - ro;
    float z = max(dot(rel, forward), 0.05);
    float x = dot(rel, right) * fovScale / z;
    float y = dot(rel, up) * fovScale / z;
    return vec2(x, y) + 0.5 * vec2(iResolution.x / iResolution.y, 1.0);
}

float rainHash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.y;
    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);

    vec3 ray_origin = vec3(-0.08, 0.26, 1.38);
    vec3 target     = vec3( 0.08, 0.54, -0.60);
    vec3 forward = normalize(target - ray_origin);
    vec3 right   = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up      = cross(right, forward);

    float fovScale = 1.15;
    vec2 p = uv - 0.5 * wh;
    vec3 ray_direction = normalize(p.x * right + p.y * up + fovScale * forward);

    vec4 res = raycast(ray_origin, ray_direction);

    // --- Небо ---
    float skyT = clamp(uv.y, 0.0, 1.0);
    vec3 skyCol = mix(vec3(0.08, 0.04, 0.18), vec3(0.01, 0.01, 0.05), smoothstep(0.05, 1.00, skyT));
    
    vec3 skyDir = normalize(vec3(p.x, uv.y, 1.0)); 
    float starHash = fract(sin(dot(floor(skyDir * 300.0), vec3(12.9898, 78.233, 45.164))) * 43758.5453);
    starHash = smoothstep(0.995, 1.0, starHash);
    skyCol += vec3(0.9, 0.9, 1.0) * starHash * smoothstep(0.3, 0.8, uv.y) * 1.2;

    vec3 col = skyCol;

    if (res.x < 1e5) {
        vec3 surface_point = ray_origin + res.x * ray_direction;
        vec3 normal        = calcNormal(surface_point);
        vec3 V             = normalize(ray_origin - surface_point);
        float fres         = pow(1.0 - max(dot(normal, V), 0.0), 4.0);

        // --- СВЕТ СТРОГО СВЕРХУ ---
        vec3 lampPos = vec3(0.1, 3.5, -0.6);
        vec3 lampDir = normalize(lampPos - surface_point);
        float lampDist = length(lampPos - surface_point);
        
        // Затухание для верхнего света
        float lampFall = 1.0 / (1.0 + 0.06 * lampDist * lampDist); 
        float ndlLamp = max(dot(normal, lampDir), 0.0);
        
        float shad = softShadow(surface_point + normal * 0.005, lampDir, 0.01, 12.0, 16.0);
        float ao   = calcAO(surface_point, normal);

        // Теплый свет сверху
        vec3 keyLight = vec3(1.0, 0.9, 0.75) * ndlLamp * lampFall * shad * 6.5;

        // Ambient / Заполняющий свет
        vec3 ambient = mix(vec3(0.05, 0.05, 0.08), vec3(0.15, 0.12, 0.2), normal.y * 0.5 + 0.5) * ao;
        vec3 fillLight = vec3(0.2, 0.3, 0.5) * max(dot(normal, normalize(ray_origin - surface_point)), 0.0) * 0.3;
        vec3 rimLight = vec3(0.25, 0.85, 1.0) * max(dot(normal, normalize(vec3(1.5, 0.5, -2.0))), 0.0) * smoothstep(0.25, 0.9, fres) * 1.5 * ao;

        col = res.yzw * (keyLight + ambient + fillLight) + rimLight;

        vec3 H = normalize(lampDir + V);
        float spec = pow(max(dot(normal, H), 0.0), 64.0);
        col += vec3(1.0, 0.9, 0.7) * spec * shad * 0.55;

        // Фиолетовое свечение от гироскутера
        float ledDist = length(surface_point - (HOVER_POS + vec3(0.0, 0.0, 0.1)));
        col += vec3(0.7, 0.2, 1.0) * exp(-ledDist * 14.0) * 0.8;

        // Мокрый асфальт: тёмный диффуз, лужа света и рваный блик
        bool isGround = surface_point.y < 0.02 && normal.y > 0.72;
        if (isGround) {
            float wetNoise = sin(surface_point.x * 8.5) * sin(surface_point.z * 7.4 + surface_point.x * 2.1);
            float wetMask = smoothstep(0.15, 0.8, wetNoise * 0.5 + 0.5);

            vec3 ledPos = HOVER_POS + vec3(0.0, 0.03, 0.02);
            vec3 Lled = normalize(ledPos - surface_point);
            float ledFall = exp(-length(ledPos - surface_point) * 1.25);
            float ndlLed = max(dot(normal, Lled), 0.0);
            col += vec3(0.42, 0.12, 0.85) * ndlLed * ledFall * (0.45 + 0.55 * wetMask);

            vec3 Hled = normalize(Lled + V);
            float specLed = pow(max(dot(normal, Hled), 0.0), 24.0);
            col += vec3(0.82, 0.40, 1.0) * specLed * ledFall * wetMask * 1.5;

            float specWide = pow(max(dot(normal, H), 0.0), 16.0);
            col += vec3(1.0, 0.88, 0.65) * specWide * shad * wetMask * 0.5;
        }

        // Туман
        float groundFog = exp(-max(surface_point.y, 0.0) * 6.0) * 0.2;
        col = mix(col, vec3(0.08, 0.06, 0.12), groundFog);

        float fogAmt = 1.0 - exp(-max(res.x - 0.3, 0.0) * 0.06);
        col = mix(col, skyCol * 0.5, clamp(fogAmt, 0.0, 0.85));
    }

    // --- БЛИКИ ---
    // Блик от фонаря (сверху)
    vec3 lampWorld = vec3(0.1, 3.5, -0.6);
    vec2 lampUV = projectToUV(lampWorld, ray_origin, right, up, forward, fovScale);
    float lampGlow = exp(-length(uv - lampUV) * 3.2); 
    col += vec3(1.0, 0.8, 0.5) * lampGlow * 2.8;

    // Блик от гироскутера
    vec3 ledWorldPos = HOVER_POS + vec3(0.0, 0.002, 0.098);
    vec2 ledUV = projectToUV(ledWorldPos, ray_origin, right, up, forward, fovScale);
    float glow = exp(-length(uv - ledUV) * 14.0);
    float streak = exp(-abs(uv.y - ledUV.y) * 60.0) * exp(-abs(uv.x - ledUV.x) * 8.0);
    col += vec3(0.82, 0.28, 1.00) * (glow * 0.6 + streak * 0.35);

    // Дождь
    vec2 rainUV = uv * wh;
    rainUV.y += iTime * 2.5;
    rainUV.x += iTime * 0.1;
    float rainCol1 = fract(sin(dot(floor(rainUV * vec2(80.0, 40.0)), vec2(127.1, 311.7))) * 43758.5453);
    float rainCol2 = fract(sin(dot(floor(rainUV * vec2(40.0, 80.0) + 100.0), vec2(127.1, 311.7))) * 43758.5453);
    float rainLines = smoothstep(0.85, 1.0, rainCol1) * 0.15 + smoothstep(0.9, 1.0, rainCol2) * 0.1;
    col += vec3(0.6, 0.7, 0.9) * rainLines;

    // Тонемаппинг
    col = acesFilm(col * 1.15); 
    
    // Виньетка
    vec2 vq = fragCoord / iResolution.xy - 0.5;
    col *= 1.0 - dot(vq, vq) * 0.35;
    
    // Цветовой сдвиг
    col = mix(col, col * vec3(0.85, 0.95, 1.15), 0.15);
    col = mix(col, col * vec3(1.1, 1.05, 0.9), 0.1);

    fragColor = vec4(col, 1.0);
}
