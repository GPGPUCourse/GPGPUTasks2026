// Alien kitten, drawn with signed distance fields.
const float MAX_DISTANCE = 30.0;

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

float smoothUnion(float a, float b, float radius)
{
    float h = clamp(0.5 + 0.5 * (b - a) / radius, 0.0, 1.0);
    return mix(b, a, h) - radius * h * (1.0 - h);
}

vec4 nearer(vec4 a, vec4 b)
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

vec4 sdBody(vec3 p)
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
    vec4 res = nearer(vec4(d, 0.62, 0.81, 0.29), vec4(lining, 0.67, 0.47, 0.39));
    res = nearer(res, vec4(sdSphere(p - tip, 0.080), 0.75, 0.94, 0.38));

    float nose = sdTrianglePrism(p - vec3(0.0, 1.371, 0.632), vec2(-0.071, 0.032),
                                vec2(0.0, -0.054), vec2(0.071, 0.032), 0.031, 0.019);
    res = nearer(res, vec4(nose, 0.64, 0.33, 0.34));
    float mouth = min(sdCapsule(p, vec3(0.0, 1.332, 0.658), vec3(0.0, 1.248, 0.649), 0.0105),
                      sdCapsule(q, vec3(0.0, 1.252, 0.649), vec3(0.098, 1.221, 0.662), 0.011));
    mouth = min(mouth, sdCapsule(q, vec3(0.098, 1.221, 0.662), vec3(0.165, 1.240, 0.663), 0.010));
    res = nearer(res, vec4(mouth, 0.13, 0.10, 0.11));

    float whiskers = sdCapsule(q, vec3(0.276, 1.305, 0.622), vec3(1.140, 1.401, 0.463), 0.0075);
    whiskers = min(whiskers, sdCapsule(q, vec3(0.279, 1.275, 0.621), vec3(1.052, 1.254, 0.474), 0.0075));
    whiskers = min(whiskers, sdCapsule(q, vec3(0.273, 1.253, 0.622), vec3(0.971, 1.142, 0.494), 0.007));
    return nearer(res, vec4(whiskers, 0.85, 0.91, 0.64));
}

vec4 sdEye(vec3 p)
{
    vec3 q = vec3(abs(p.x) - 0.333, p.y - 1.595, p.z - 0.575);
    q.xy = mat2(0.99, -0.14, 0.14, 0.99) * q.xy;
    vec3 radii = vec3(0.215, p.x < 0.0 ? 0.102 : 0.128, 0.128);
    return vec4(sdEllipsoid(q, radii), 0.033, 0.060, 0.023);
}

vec4 sdTotal(vec3 p)
{
    // The paws are at y = 0.30 in the kitten's local coordinates.
    vec3 kitten = p + vec3(0.0, 0.30, 0.0);
    vec4 ground = vec4(sdPlane(p), 0.19, 0.17, 0.24);
    return nearer(ground, nearer(sdBody(kitten), sdEye(kitten)));
}

vec3 calcNormal(vec3 p)
{
    const vec2 h = vec2(0.0001, 0.0);
    return normalize(vec3(sdTotal(p + h.xyy).x - sdTotal(p - h.xyy).x,
                          sdTotal(p + h.yxy).x - sdTotal(p - h.yxy).x,
                          sdTotal(p + h.yyx).x - sdTotal(p - h.yyx).x));
}

vec4 raycast(vec3 origin, vec3 direction)
{
    float t = 0.0;
    for (int step = 0; step < 200; ++step) {
        vec4 res = sdTotal(origin + t * direction);
        if (res.x < 0.001)
            return vec4(t, res.yzw);
        t += res.x;
        if (t >= MAX_DISTANCE)
            break;
    }
    return vec4(MAX_DISTANCE, vec3(0.0));
}

float shading(vec3 p, vec3 lightSource, vec3 normal)
{
    vec3 lightDir = normalize(lightSource - p);
    return clamp(dot(lightDir, normal), 0.5, 1.0);
}

float specular(vec3 p, vec3 lightSource, vec3 normal, vec3 camera)
{
    vec3 reflected = reflect(normalize(p - lightSource), normal);
    vec3 viewDir = normalize(camera - p);
    return pow(max(dot(reflected, viewDir), 0.0), 30.0);
}

float castShadow(vec3 p, vec3 lightSource)
{
    vec3 lightToSurface = p - lightSource;
    float shadowHit = raycast(lightSource, normalize(lightToSurface)).x;
    return shadowHit + 0.001 < length(lightToSurface) ? 0.5 : 1.0;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    vec3 camera = vec3(0.17, 2.00, 5.06);
    vec3 forward = normalize(vec3(0.0, 1.03, 0.04) - camera);
    vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, forward);
    vec3 ray = normalize(1.36 * forward + uv.x * right + uv.y * up);
    vec4 hit = raycast(camera, ray);

    vec3 color = vec3(0.13, 0.10, 0.18);
    if (hit.x < MAX_DISTANCE) {
        vec3 p = camera + hit.x * ray;
        vec3 normal = calcNormal(p);
        vec3 lightSource = vec3(1.0, 10.0, 10.0);
        // Offset the shadow test so it does not immediately hit the same surface.
        float shadow = castShadow(p + 0.008 * normal, lightSource);
        float shade = min(shading(p, lightSource, normal), shadow);
        color = hit.yzw * shade + vec3(0.35 * specular(p, lightSource, normal, camera));
    }
    fragColor = vec4(color, 1.0);
}
