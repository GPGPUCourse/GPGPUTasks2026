// Alien kitten resting on a flying saucer.
// The Image pass uses only iResolution and needs no texture channels.

const float BODY = 1.0;
const float EYE = 2.0;
const float EAR = 3.0;
const float MOUTH = 4.0;
const float NOSE = 5.0;
const float WHISKER = 6.0;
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

float halfPlane(vec2 p, vec2 a, vec2 b)
{
    vec2 side = normalize(b - a);
    return dot(p - a, vec2(side.y, -side.x));
}

float segmentDistanceSquared(vec2 p, vec2 a, vec2 b)
{
    vec2 side = b - a;
    vec2 delta = p - a - side * clamp(dot(p - a, side) / dot(side, side), 0.0, 1.0);
    return dot(delta, delta);
}

// Use the nearest edge for the distance and the half-planes for the sign.
float sdTrianglePrism(vec3 p, vec2 a, vec2 b, vec2 c, float depth, float bevel)
{
    float outside = max(halfPlane(p.xy, a, b), max(halfPlane(p.xy, b, c), halfPlane(p.xy, c, a)));
    float dist2 = min(segmentDistanceSquared(p.xy, a, b),
                      min(segmentDistanceSquared(p.xy, b, c), segmentDistanceSquared(p.xy, c, a)));
    vec2 d = vec2(sign(outside) * sqrt(dist2), abs(p.z) - depth);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - bevel;
}

vec3 eyeLocal(vec3 p)
{
    vec3 q = vec3(abs(p.x) - 0.333, p.y - 1.595, p.z - 0.575);
    q.xy = mat2(0.99, -0.14, 0.14, 0.99) * q.xy;
    return q;
}

vec3 eyeRadii(float x)
{
    return vec3(0.215, x < 0.0 ? 0.102 : 0.128, 0.128);
}

vec2 sdBody(vec3 p)
{
    vec3 q = vec3(abs(p.x), p.yz);
    float belly = sdEllipsoid(p - vec3(0.0, 0.92, -0.05), vec3(0.58, 0.64, 0.47));
    float head = sdEllipsoid(p - vec3(0.0, 1.68, 0.09), vec3(0.84, 0.60, 0.53));
    float haunch = sdEllipsoid(q - vec3(0.36, 0.55, -0.02), vec3(0.32, 0.25, 0.36));
    float frontLeg = sdCapsule(q, vec3(0.225, 0.91, 0.26), vec3(0.23, 0.45, 0.36), 0.147);
    float paw = sdEllipsoid(q - vec3(0.235, 0.444, 0.44), vec3(0.185, 0.145, 0.235));
    float muzzle = sdEllipsoid(q - vec3(0.137, 1.336, 0.528), vec3(0.193, 0.132, 0.162));
    float cheek = sdEllipsoid(q - vec3(0.45, 1.405, 0.23), vec3(0.36, 0.30, 0.37));
    float d = smoothUnion(belly, head, 0.17);
    d = smoothUnion(d, haunch, 0.16);
    d = smoothUnion(d, min(frontLeg, paw), 0.105);
    d = smoothUnion(d, cheek, 0.12);
    d = smoothUnion(d, muzzle, 0.082);

    // The asymmetric tail curls behind the right haunch.
    float tail = sdCapsule(p, vec3(0.36, 0.47, -0.20), vec3(0.79, 0.45, -0.20), 0.130);
    tail = smoothUnion(tail, sdCapsule(p, vec3(0.79, 0.45, -0.20), vec3(1.13, 0.57, -0.14), 0.125), 0.10);
    tail = smoothUnion(tail, sdCapsule(p, vec3(1.13, 0.57, -0.14), vec3(1.20, 0.80, -0.10), 0.115), 0.10);
    tail = smoothUnion(tail, sdCapsule(p, vec3(1.20, 0.80, -0.10), vec3(1.06, 0.97, -0.07), 0.105), 0.10);
    d = smoothUnion(d, tail, 0.12);

    vec3 ear = vec3(q.xy, q.z - 0.11 + 0.28 * (q.y - 1.94));
    float outer = sdTrianglePrism(ear, vec2(0.46, 1.92), vec2(0.84, 1.81),
                                 vec2(0.82, 2.22), 0.112, 0.070);
    float lining = sdTrianglePrism(ear - vec3(0.0, 0.0, 0.174),
                                  vec2(0.58, 1.944), vec2(0.79, 1.886),
                                  vec2(0.79, 2.151), 0.012, 0.026);
    d = smoothUnion(d, outer, 0.13);

    float side = p.x < 0.0 ? -1.0 : 1.0;
    vec3 tip = vec3(side * (0.36 + 0.03 * side), 2.676 + 0.058 * side, 0.093);
    vec3 mid = vec3(side * 0.305, 2.355, 0.055);
    float stalk = smoothUnion(sdCapsule(p, vec3(side * 0.278, 2.12, 0.035), mid, 0.047),
                              sdCapsule(p, mid, tip, 0.033), 0.05);
    d = smoothUnion(d, stalk, 0.10);
    vec2 res = nearer(vec2(d, BODY), vec2(lining, EAR));
    res = nearer(res, vec2(sdSphere(p - tip, 0.080), BULB));

    float nose = sdTrianglePrism(p - vec3(0.0, 1.371, 0.632), vec2(-0.071, 0.032),
                                vec2(0.0, -0.054), vec2(0.071, 0.032), 0.031, 0.019);
    res = nearer(res, vec2(nose, NOSE));
    float mouth = min(sdCapsule(p, vec3(0.0, 1.332, 0.658), vec3(0.0, 1.248, 0.649), 0.0105),
                      sdCapsule(q, vec3(0.0, 1.252, 0.649), vec3(0.098, 1.221, 0.662), 0.011));
    mouth = min(mouth, sdCapsule(q, vec3(0.098, 1.221, 0.662), vec3(0.165, 1.240, 0.663), 0.010));
    res = nearer(res, vec2(mouth, MOUTH));

    float whiskers = sdCapsule(q, vec3(0.276, 1.305, 0.622), vec3(1.140, 1.401, 0.463), 0.0075);
    whiskers = min(whiskers, sdCapsule(q, vec3(0.279, 1.275, 0.621), vec3(1.052, 1.254, 0.474), 0.0075));
    whiskers = min(whiskers, sdCapsule(q, vec3(0.273, 1.253, 0.622), vec3(0.971, 1.142, 0.494), 0.007));
    return nearer(res, vec2(whiskers, WHISKER));
}

vec2 sdEye(vec3 p)
{
    return vec2(sdEllipsoid(eyeLocal(p), eyeRadii(p.x)), EYE);
}

vec2 sdTotal(vec3 p)
{
    vec3 deck = vec3(p.x, p.y - 0.182, p.z * 1.09);
    float platform = 0.91 * (sdCylinder(deck, 1.48, 0.052) - 0.062);
    vec2 scenery = nearer(vec2(sdPlane(p), FLOOR), vec2(platform, STAGE));

    // The box encloses the creature and props. Farther away only its distance matters.
    vec3 q = abs(p - vec3(0.0, 1.55, 0.05)) - vec3(1.38, 1.31, 0.84);
    float box = length(max(q, 0.0));
    if (box > 0.10)
        return nearer(scenery, vec2(box, BODY));

    return nearer(scenery, nearer(sdBody(p), sdEye(p)));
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
    return clamp(1.0 - 1.5 * blocked, 0.32, 1.0);
}

vec3 eyeColor(vec3 p)
{
    vec3 local = eyeLocal(p) / eyeRadii(p.x);
    vec2 uv = vec2(local.x * sign(p.x), local.y);
    float rim = smoothstep(0.46, 0.99, length(uv));
    vec3 glass = mix(vec3(0.009, 0.012, 0.022), vec3(0.028, 0.070, 0.033), rim);
    float sparkle = 1.0 - smoothstep(0.10, 0.125, length((uv - vec2(-0.22, 0.32)) * vec2(0.68, 1.0)));
    float small = 1.0 - smoothstep(0.052, 0.075, length(uv - vec2(0.15, 0.11)));
    float front = smoothstep(0.0, 0.36, local.z);
    return mix(glass, vec3(0.78, 0.97, 0.75), max(sparkle, small) * front);
}

float deckLights(vec3 p)
{
    vec2 q = vec2(p.x, 1.09 * p.z);
    float lamp = abs(fract(atan(q.x, q.y) * (18.0 / 6.2831853) + 0.5) - 0.5);
    return (1.0 - smoothstep(0.10, 0.14, lamp))
           * (1.0 - smoothstep(0.014, 0.027, abs(p.y - 0.181)))
           * smoothstep(1.49, 1.54, length(q));
}

vec3 albedo(vec3 p, float id)
{
    if (id == EYE) return eyeColor(p);
    if (id == EAR) return vec3(0.54, 0.37, 0.27);
    if (id == MOUTH) return vec3(0.033, 0.015, 0.045);
    if (id == NOSE) return vec3(0.47, 0.20, 0.21);
    if (id == WHISKER) return vec3(0.68, 0.77, 0.37);
    if (id == BULB) return vec3(0.66, 0.92, 0.26);
    if (id == STAGE) {
        float r = length(vec2(p.x, p.z * 1.09));
        float ring = 1.0 - smoothstep(0.008, 0.016, abs(r - 1.37));
        vec3 metal = mix(vec3(0.095, 0.118, 0.19), vec3(0.22, 0.34, 0.44), ring * step(0.26, p.y));
        return mix(metal, vec3(0.31, 0.87, 0.79), deckLights(p));
    }
    if (id == FLOOR) return vec3(0.043, 0.038, 0.093);

    vec3 green = mix(vec3(0.19, 0.40, 0.053), vec3(0.46, 0.68, 0.128), smoothstep(0.3, 2.44, p.y));
    float bib = (1.0 - smoothstep(0.0, 1.0, length((p.xy - vec2(0.0, 0.863)) / vec2(0.40, 0.39))));
    vec2 muzzle = vec2(abs(p.x) - 0.125, p.y - 1.32) / vec2(0.25, 0.135);
    float muzzleMask = (1.0 - smoothstep(0.2, 1.0, length(muzzle))) * smoothstep(0.52, 0.63, p.z);
    green = mix(green, vec3(0.57, 0.68, 0.30), max(0.44 * bib, 0.42 * muzzleMask));
    float stripe = 1.0 - smoothstep(0.026, 0.048, abs(abs(p.x) - 0.121));
    stripe *= smoothstep(1.78, 1.88, p.y) * (1.0 - smoothstep(1.98, 2.08, p.y));
    green *= 1.0 - 0.16 * stripe * smoothstep(0.37, 0.51, p.z);
    return green;
}

float hash21(vec2 p)
{
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

vec3 background(vec2 uv)
{
    float halo = exp(-7.0 * dot(uv - vec2(0.0, 0.07), uv - vec2(0.0, 0.07)));
    vec3 sky = vec3(0.016, 0.012, 0.045) + vec3(0.087, 0.066, 0.127) * halo;
    vec2 grid = uv * 21.0;
    vec2 cell = floor(grid);
    float seed = hash21(cell);
    vec2 point = 0.18 + 0.64 * vec2(hash21(cell + 3.7), hash21(cell - 8.3));
    float d = length(fract(grid) - point);
    float star = (1.0 - smoothstep(0.013, 0.036, d)) + 0.10 * exp(-95.0 * d * d);
    vec2 moon = uv - vec2(-0.435, 0.273);
    float crescent = max(length(moon) - 0.057, 0.053 - length(moon - vec2(0.025, 0.019)));
    sky += (1.0 - smoothstep(-0.002, 0.002, crescent)) * vec3(0.49, 0.61, 0.70);
    return sky + star * smoothstep(0.67, 0.995, seed) * vec3(0.57, 0.68, 0.59);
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
            vis = mix(0.28, 1.0, visibility(p + 0.003 * n, key));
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
        color += 0.10 * fresnel * back * vec3(0.57, 0.88, 0.75);
        if (hit.y == BULB) color += 0.32 * vec3(0.57, 0.83, 0.18);
        if (hit.y == STAGE) color += 0.45 * deckLights(p) * vec3(0.22, 0.90, 0.77);
        float fog = 1.0 - exp(-0.045 * max(hit.x - 4.7, 0.0) * max(hit.x - 4.7, 0.0));
        color = mix(color, sky, fog);
    }

    return color;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec3 origin = vec3(0.17, 2.30, 5.06);
    vec3 forward = normalize(vec3(0.0, 1.33, 0.04) - origin);
    vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, forward);

    vec3 col = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        vec2 offset = vec2(float(i % 2), float(i / 2)) * 0.5 - 0.25;
        vec2 uv = (fragCoord + offset - 0.5 * iResolution.xy) / iResolution.y;
        vec3 rd = normalize(1.36 * forward + uv.x * right + uv.y * up);
        col += shadeRay(origin, rd, uv);
    }
    col *= 0.25;
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    col *= 1.0 - 0.34 * smoothstep(0.25, 0.88, length(uv));
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
