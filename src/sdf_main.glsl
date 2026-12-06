// Shadertoy Image shader. Distances are in x and linear RGB is in yzw.
float sdSphere(vec3 p, float radius)
{
    return length(p) - radius;
}

float sdCapsule(vec3 p, vec3 a, vec3 b, float radius)
{
    vec3 ab = b - a;
    float t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    return length(p - a - t * ab) - radius;
}

float smoothUnion(float a, float b, float radius)
{
    float h = max(radius - abs(a - b), 0.0) / radius;
    return min(a, b) - 0.25 * radius * h * h;
}

vec4 nearest(vec4 a, vec4 b)
{
    return a.x < b.x ? a : b;
}

vec4 sdBody(vec3 p)
{
    vec3 q = p - vec3(0.0, 0.63, 0.0);
    // The smallest axis keeps the scaled sphere distance conservative.
    float body = (length(q / vec3(0.46, 0.57, 0.36)) - 1.0) * 0.36;
    vec3 side = vec3(abs(p.x), p.yz);
    float arm = sdCapsule(side, vec3(0.34, 0.69, 0.0),
                         vec3(0.54, 0.40, 0.05), 0.075);
    float foot = sdCapsule(side, vec3(0.19, 0.25, 0.0),
                          vec3(0.22, 0.09, 0.09), 0.09);
    float horn = sdCapsule(side, vec3(0.24, 1.04, 0.0),
                          vec3(0.31, 1.23, 0.0), 0.06);
    float d = smoothUnion(body, arm, 0.085);
    d = smoothUnion(d, foot, 0.075);
    d = smoothUnion(d, horn, 0.07);

    // Cut a little smile into the front of the body.
    float smile = sdCapsule(vec3(p.x, p.y - 1.1 * p.x * p.x, p.z),
                            vec3(-0.12, 0.49, 0.347),
                            vec3(0.12, 0.49, 0.347), 0.026) * 0.7;
    vec3 green = mix(vec3(0.07, 0.36, 0.045), vec3(0.32, 0.82, 0.08),
                     smoothstep(0.15, 1.15, p.y));
    return vec4(max(d, -smile), d >= -smile ? green : vec3(0.14, 0.025, 0.055));
}

vec4 sdEye(vec3 p)
{
    vec3 q = p - vec3(0.0, 0.87, 0.275);
    float white = sdSphere(q, 0.224);
    float iris = sdSphere(q - vec3(0.018, 0.008, 0.146), 0.104);
    float pupil = sdSphere(q - vec3(0.023, 0.011, 0.210), 0.056);
    return nearest(nearest(vec4(white, 0.94, 0.98, 0.87),
                           vec4(iris, 0.035, 0.57, 0.62)),
                   vec4(pupil, 0.008, 0.017, 0.024));
}

vec4 sdTotal(vec3 p)
{
    return nearest(nearest(sdBody(p), sdEye(p)),
                   vec4(p.y, 0.47, 0.19, 0.13));
}

vec3 calcNormal(vec3 p)
{
    const vec2 h = vec2(0.001, 0.0);
    return normalize(vec3(sdTotal(p + h.xyy).x - sdTotal(p - h.xyy).x,
                          sdTotal(p + h.yxy).x - sdTotal(p - h.yxy).x,
                          sdTotal(p + h.yyx).x - sdTotal(p - h.yyx).x));
}

vec4 raycast(vec3 origin, vec3 direction)
{
    float t = 0.0;
    for (int i = 0; i < 160; ++i) {
        vec4 samplePoint = sdTotal(origin + t * direction);
        if (samplePoint.x < 0.00065) return vec4(t, samplePoint.yzw);
        t += samplePoint.x;
        if (t > 20.0) break;
    }
    return vec4(-1.0);
}

float softShadow(vec3 p, vec3 light)
{
    vec3 dir = normalize(light - p);
    float limit = length(light - p);
    float t = 0.01;
    float shade = 1.0;
    for (int i = 0; i < 56; ++i) {
        if (t >= limit) break;
        float d = sdTotal(p + t * dir).x;
        if (d < 0.00065) return 0.0;
        shade = min(shade, 12.0 * d / t);
        t += clamp(d, 0.005, 0.3);
    }
    return shade;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
    vec3 origin = vec3(0.20, 1.10, 3.40);
    vec3 forward = normalize(vec3(0.0, 0.61, 0.0) - origin);
    vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, forward);
    vec3 direction = normalize(2.25 * forward + uv.x * right + uv.y * up);
    vec3 bg = mix(vec3(0.025, 0.065, 0.09), vec3(0.14, 0.31, 0.34),
                  exp(-0.9 * dot(uv, uv)));
    vec4 hit = raycast(origin, direction);
    vec3 color = bg;
    if (hit.x >= 0.0) {
        vec3 p = origin + hit.x * direction;
        vec3 n = calcNormal(p);
        vec3 light = vec3(-2.2, 3.5, 2.6);
        vec3 lightDir = normalize(light - p);
        float shadow = softShadow(p + n * 0.003, light);
        float diffuse = max(dot(n, lightDir), 0.0);
        float specular = pow(max(dot(n, normalize(lightDir - direction)), 0.0), 44.0);
        float rim = pow(1.0 - clamp(dot(n, -direction), 0.0, 1.0), 3.0);
        vec3 lit = hit.yzw * (0.33 + 0.67 * diffuse * shadow)
                   + 0.40 * specular * shadow + rim * vec3(0.05, 0.11, 0.12);
        color = mix(lit, bg, smoothstep(4.5, 16.0, hit.x));
    }
    fragColor = vec4(pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
