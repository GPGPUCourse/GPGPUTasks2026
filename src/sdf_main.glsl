// Moon Garden. A still scene built from signed distance fields.
// The Image pass uses only iResolution and needs no texture channels.

const float BODY = 1.0;
const float EYE = 2.0;
const float EAR = 3.0;
const float MOUTH = 4.0;
const float CAP = 5.0;
const float STEM = 6.0;
const float BULB = 7.0;
const float STAGE = 8.0;
const float FLOOR = 9.0;
const float FAR = 24.0;

float sdSphere(vec3 p, float r)
{
    return length(p) - r;
}

float sdPlane(vec3 p)
{
    return p.y;
}

// The smallest radius makes this a conservative distance for sphere tracing.
float sdEllipsoid(vec3 p, vec3 r)
{
    return (length(p / r) - 1.0) * min(r.x, min(r.y, r.z));
}

float sdCapsule(vec3 p, vec3 a, vec3 b, float r)
{
    vec3 ab = b - a;
    return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0)) - r;
}

float sdCylinder(vec3 p, float r, float h)
{
    vec2 d = vec2(length(p.xz) - r, abs(p.y) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float smoothUnion(float a, float b, float radius)
{
    float h = clamp(0.5 + 0.5 * (b - a) / radius, 0.0, 1.0);
    return mix(b, a, h) - radius * h * (1.0 - h);
}

vec2 nearer(vec2 a, vec2 b)
{
    return a.x < b.x ? a : b;
}

vec3 eyeCenter(float x)
{
    return vec3(x < 0.0 ? -0.365 : 0.365, 1.50, 0.570);
}

vec3 bulbCenter()
{
    return vec3(0.14, 2.49, 0.03);
}

vec2 sdBody(vec3 p)
{
    vec3 q = vec3(abs(p.x), p.yz);
    float belly = sdEllipsoid(p - vec3(0.0, 0.99, 0.0), vec3(0.80, 0.70, 0.61));
    float head = sdEllipsoid(p - vec3(0.0, 1.43, 0.0), vec3(0.88, 0.63, 0.64));
    float feet = sdEllipsoid(q - vec3(0.50, 0.37, 0.34), vec3(0.30, 0.165, 0.31));
    float arm = sdCapsule(q, vec3(0.63, 1.10, 0.02), vec3(0.89, 0.67, 0.13), 0.155);

    float d = smoothUnion(belly, head, 0.21);
    d = smoothUnion(d, feet, 0.15);
    d = smoothUnion(d, arm, 0.12);

    // Cut a shallow smile along a parabola on the front of the belly.
    float x = clamp(p.x, -0.215, 0.215);
    vec3 curve = vec3(x, 1.075 + 1.35 * x * x, 0.625 - 0.23 * x * x);
    float cut = -0.8 * (length(p - curve) - 0.050);
    vec2 res = vec2(max(d, cut), cut > d ? MOUTH : BODY);

    vec3 ear = q - vec3(0.65, 1.99, 0.025);
    ear.xy = mat2(0.925, 0.38, -0.38, 0.925) * ear.xy;
    float outer = sdEllipsoid(ear, vec3(0.225, 0.43, 0.18));
    float lining = sdEllipsoid(ear - vec3(0.0, 0.05, 0.105), vec3(0.131, 0.31, 0.087));
    res = nearer(res, vec2(outer, BODY));
    res = nearer(res, vec2(lining, EAR));

    vec3 tip = bulbCenter();
    float stalk = min(sdCapsule(p, vec3(0.0, 1.98, 0.0), vec3(0.04, 2.29, 0.0), 0.048),
                      sdCapsule(p, vec3(0.04, 2.29, 0.0), tip, 0.037));
    res = nearer(res, vec2(stalk, BODY));
    return nearer(res, vec2(sdSphere(p - tip, 0.115), BULB));
}

vec2 sdEye(vec3 p)
{
    return vec2(sdSphere(p - eyeCenter(p.x), 0.337), EYE);
}

vec2 mushroom(vec3 p, vec3 base, float height, float size)
{
    vec3 q = p - base;
    float stem = sdCapsule(q, vec3(0.0), vec3(0.0, height, 0.0), 0.19 * size);
    vec3 capCenter = vec3(0.0, height, 0.0);
    float cap = sdEllipsoid(q - capCenter, size * vec3(1.0, 0.54, 1.0));
    return nearer(vec2(stem, STEM), vec2(cap, CAP));
}

vec2 sdTotal(vec3 p)
{
    float platform = sdCylinder(p - vec3(0.0, 0.087, 0.0), 1.45, 0.085) - 0.026;
    vec2 scenery = nearer(vec2(sdPlane(p), FLOOR), vec2(platform, STAGE));

    // The box encloses the creature and props. Farther away only its distance matters.
    vec3 q = abs(p - vec3(0.0, 1.40, 0.12)) - vec3(1.49, 1.31, 0.85);
    float box = length(max(q, 0.0));
    if (box > 0.10)
        return nearer(scenery, vec2(box, BODY));

    vec2 res = nearer(sdBody(p), sdEye(p));
    res = nearer(res, mushroom(p, vec3(-1.11, 0.20, 0.30), 0.41, 0.163));
    res = nearer(res, mushroom(p, vec3(-1.24, 0.20, 0.57), 0.24, 0.114));
    res = nearer(res, mushroom(p, vec3(1.12, 0.20, 0.42), 0.31, 0.142));
    return nearer(scenery, res);
}

vec3 calcNormal(vec3 p)
{
    const vec2 h = vec2(0.0007, 0.0);
    return normalize(vec3(sdTotal(p + h.xyy).x - sdTotal(p - h.xyy).x,
                          sdTotal(p + h.yxy).x - sdTotal(p - h.yxy).x,
                          sdTotal(p + h.yyx).x - sdTotal(p - h.yyx).x));
}

vec2 raycast(vec3 origin, vec3 direction)
{
    float t = 0.0;
    for (int step = 0; step < 152; ++step) {
        vec2 hit = sdTotal(origin + t * direction);
        if (hit.x < 0.00045 + 0.00010 * t)
            return vec2(t, hit.y);
        t += hit.x;
        if (t >= FAR) break;
    }
    return vec2(FAR, 0.0);
}

float visibility(vec3 p, vec3 light)
{
    float shade = 1.0;
    float t = 0.016;
    for (int step = 0; step < 36; ++step) {
        float d = sdTotal(p + t * light).x;
        if (d < 0.00065) return 0.0;
        shade = min(shade, 11.0 * d / t);
        t += clamp(d, 0.018, 0.24);
        if (t > 4.0) break;
    }
    return shade;
}

float ambientOcclusion(vec3 p, vec3 n)
{
    float blocked = 0.0;
    float weight = 1.0;
    for (int i = 1; i <= 4; ++i) {
        float h = 0.065 * float(i);
        blocked += weight * max(h - sdTotal(p + n * h).x, 0.0);
        weight *= 0.64;
    }
    return clamp(1.0 - 2.3 * blocked, 0.25, 1.0);
}

vec3 eyeColor(vec3 p)
{
    vec3 local = (p - eyeCenter(p.x)) / 0.337;
    vec2 uv = local.xy - vec2(0.044, 0.010);
    float r = length(uv);
    float a = atan(uv.y, uv.x);
    float rays = 0.5 + 0.5 * sin(43.0 * a + 8.0 * r + sin(17.0 * a));
    vec3 amber = mix(vec3(0.38, 0.11, 0.018), vec3(1.0, 0.59, 0.12), 0.65 * rays + 0.25);
    amber *= mix(1.0, 0.32, smoothstep(0.43, 0.53, r));
    float pupil = 1.0 - smoothstep(0.266, 0.285, length(uv * vec2(1.18, 0.9)));
    amber = mix(amber, vec3(0.009, 0.016, 0.028), pupil);
    float iris = (1.0 - smoothstep(0.522, 0.54, r)) * smoothstep(0.0, 0.24, local.z);
    vec3 color = mix(vec3(0.93, 0.92, 0.79), amber, iris);
    float sparkle = 1.0 - smoothstep(0.069, 0.083, length(uv - vec2(-0.15, 0.18)));
    float small = 1.0 - smoothstep(0.027, 0.040, length(uv - vec2(0.18, -0.13)));
    return mix(color, vec3(1.0, 0.98, 0.86), max(sparkle, small) * iris);
}

vec3 albedo(vec3 p, float id)
{
    if (id == EYE) return eyeColor(p);
    if (id == EAR) return vec3(0.75, 0.25, 0.26);
    if (id == MOUTH) return vec3(0.033, 0.015, 0.045);
    if (id == CAP) return vec3(0.98, 0.30, 0.095);
    if (id == STEM) return vec3(0.57, 0.36, 0.17);
    if (id == BULB) return vec3(1.0, 0.66, 0.19);
    if (id == STAGE) {
        float r = length(p.xz);
        float rings = 1.0 - smoothstep(0.008, 0.015, abs(r - 1.32));
        rings += 1.0 - smoothstep(0.005, 0.011, abs(r - 1.38));
        return mix(vec3(0.046, 0.15, 0.19), vec3(0.32, 0.50, 0.36), rings * step(0.19, p.y));
    }
    if (id == FLOOR) return vec3(0.043, 0.080, 0.12);

    vec3 green = mix(vec3(0.034, 0.27, 0.245), vec3(0.21, 0.65, 0.45), smoothstep(0.43, 1.99, p.y));
    vec2 cheek = vec2(abs(p.x) - 0.555, p.y - 1.15) / vec2(0.147, 0.089);
    float blush = (1.0 - smoothstep(0.25, 1.0, length(cheek))) * smoothstep(0.37, 0.51, p.z);
    vec3 skin = mix(green, vec3(0.70, 0.35, 0.24), 0.75 * blush);
    vec2 mark = vec2(abs(p.x), p.y);
    float dots = min(length(mark - vec2(0.51, 1.17)),
                     min(length(mark - vec2(0.574, 1.195)), length(mark - vec2(0.613, 1.145))));
    return mix(skin, vec3(0.86, 0.65, 0.38), (1.0 - smoothstep(0.010, 0.017, dots)) * blush);
}

float hash21(vec2 p)
{
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

vec3 background(vec2 uv)
{
    float halo = exp(-7.0 * dot(uv - vec2(0.0, 0.07), uv - vec2(0.0, 0.07)));
    vec3 sky = vec3(0.012, 0.023, 0.048) + vec3(0.028, 0.087, 0.091) * halo;
    vec2 grid = uv * 21.0;
    vec2 cell = floor(grid);
    float seed = hash21(cell);
    vec2 point = 0.18 + 0.64 * vec2(hash21(cell + 3.7), hash21(cell - 8.3));
    float d = length(fract(grid) - point);
    float star = (1.0 - smoothstep(0.013, 0.036, d)) + 0.10 * exp(-95.0 * d * d);
    return sky + star * smoothstep(0.72, 0.995, seed) * vec3(0.57, 0.68, 0.48);
}

vec3 shadeRay(vec3 ro, vec3 rd, vec2 uv)
{
    vec2 hit = raycast(ro, rd);
    vec3 sky = background(uv);
    vec3 color = sky;
    if (hit.y > 0.0) {
        vec3 p = ro + hit.x * rd;
        vec3 n = calcNormal(p);
        vec3 key = normalize(vec3(-2.8, 4.0, 3.0));
        vec3 rim = normalize(vec3(2.0, 2.2, -2.0));
        float vis = 1.0;
        float ao;
        if (hit.y == FLOOR) {
            // A broad contact shadow under the platform keeps the background smooth.
            ao = mix(0.35, 1.0, smoothstep(1.38, 1.88, length(p.xz - vec2(0.14, -0.12))));
        } else {
            vis = visibility(p + 0.003 * n, key);
            ao = ambientOcclusion(p, n);
        }
        float diff = max(dot(n, key), 0.0) * vis;
        float back = max(dot(n, rim), 0.0);
        vec3 base = albedo(p, hit.y);
        color = base * (vec3(0.26, 0.37, 0.47) * ao +
                        vec3(1.10, 0.91, 0.70) * 0.73 * diff +
                        vec3(0.20, 0.82, 0.74) * 0.45 * back);
        float gloss = hit.y == EYE ? 94.0 : 35.0;
        float strength = hit.y == EYE ? 0.30 : 0.12;
        float spec = pow(max(dot(n, normalize(key - rd)), 0.0), gloss);
        float fresnel = pow(1.0 - max(dot(n, -rd), 0.0), 4.0);
        color += strength * vis * spec * vec3(1.0, 0.88, 0.68);
        color += 0.10 * fresnel * back * vec3(0.26, 0.95, 0.86);
        if (hit.y == BULB) color += 0.7 * vec3(1.0, 0.57, 0.13);
        if (hit.y == CAP) color += 0.10 * vec3(0.7, 0.24, 0.038);
        float fog = 1.0 - exp(-0.045 * max(hit.x - 4.7, 0.0) * max(hit.x - 4.7, 0.0));
        color = mix(color, sky, fog);
    }

    // A soft glow around the luminous antenna, clipped by nearer geometry.
    float bulbT = dot(bulbCenter() - ro, rd);
    float d = length(ro + bulbT * rd - bulbCenter());
    if (bulbT < hit.x + 0.13)
        color += 0.20 * exp(-32.0 * d * d) * vec3(1.0, 0.54, 0.16);
    return color;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec3 origin = vec3(0.42, 2.38, 5.10);
    vec3 forward = normalize(vec3(0.0, 1.19, 0.04) - origin);
    vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, forward);

    vec3 col = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        vec2 offset = vec2(float(i % 2), float(i / 2)) * 0.5 - 0.25;
        vec2 uv = (fragCoord + offset - 0.5 * iResolution.xy) / iResolution.y;
        vec3 rd = normalize(1.46 * forward + uv.x * right + uv.y * up);
        col += shadeRay(origin, rd, uv);
    }
    col *= 0.25;
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    col *= 1.0 - 0.34 * smoothstep(0.25, 0.88, length(uv));
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
