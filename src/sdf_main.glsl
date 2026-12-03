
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

// косинус который пропускает некоторые периоды, удобно чтобы махать ручкой не все время
float lazycos(float angle)
{
    int nsleep = 10;

    int iperiod = int(angle / 6.28318530718) % nsleep;
    if (iperiod < 3) {
        return cos(angle);
    }

    return 1.0;
}

float sdCapsule(vec3 p, vec3 a, vec3 b, float r)
{
    vec3 pa = p - a;
    vec3 ba = b - a;

    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);

    return length(pa - ba * h) - r;
}

float sdBlinkCapsule(vec3 p, vec3 a, vec3 b, float r, float opening)
{
    float centerY = 0.87;

    vec3 q = p;
    q.y = centerY + (q.y - centerY) / opening;

    float d = sdCapsule(q, a, b, r) * opening;

    a.y = centerY + (a.y - centerY) * opening;
    b.y = centerY + (b.y - centerY) * opening;

    float bound = sdCapsule(p, a, b, r);

    return max(d, bound);
}

float smin(float a, float b, float k)
{
    float h = max(1.0 - abs(a - b) / k, 0.0);

    return min(a, b) - k * h * h / 4.0;
}

float sdEllipsoid(vec3 p, vec3 r)
{
    float k = min(r.x, min(r.y, r.z));

    return (length(p / r) - 1.0) * k;
}

// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
vec4 sdBody(vec3 p)
{
    float d1;
    float d2;
    float d3;
    float d4;
    float d5;
    float d6;
    float d;

    // TODO
    d1 = sdSphere((p - vec3(0.0, 0.35, -0.7)), 0.35);
    d2 = sdSphere((p - vec3(0.0, 0.9, -0.7)), 0.25);
    d3 = sdCapsule(p, vec3(-0.23, 0.48, -0.7), vec3(-0.55, 0.25, -0.7), 0.09);

    float wave = 0.12 * lazycos(iTime * 4.0);

    vec3 rightShoulder = vec3(0.23, 0.48, -0.7);
    vec3 rightHand     = vec3(0.65, 0.48 + wave, -0.7);

    d4 = sdCapsule(p, rightShoulder, rightHand, 0.09);

    d5 = sdEllipsoid(p - vec3(-0.17, 0.0, -0.6), vec3(0.13, 0.08, 0.18));
    d6 = sdEllipsoid(p - vec3(0.17, 0.0, -0.6), vec3(0.13, 0.08, 0.18));

    d = smin(d1, d2, 0.08);
    d = smin(d, d3, 0.03);
    d = smin(d, d4, 0.03);
    d = smin(d, d5, 0.05);
    d = smin(d, d6, 0.05);

    float mouth = sdEllipsoid(p - vec3(0.0, 0.765, -0.49), vec3(0.06, 0.025, 0.08));

    vec3 color = vec3(0.64, 0.53, 0.85);

    if (-mouth > d) {
        color = vec3(0.12, 0.025, 0.04);
    }

    d = max(d, -mouth);

    // return distance and color
    return vec4(d, color);
}

vec4 sdEye(vec3 p)
{
    float phase = mod(iTime, 4.0);

    float opening = mix(0.1, 1.0, smoothstep(0.03, 0.16, abs(phase - 2.0)));

    float wl = sdBlinkCapsule(p, vec3(-0.10, 0.90, -0.45), vec3(-0.10, 0.84, -0.45), 0.055, opening);

    float wr = sdBlinkCapsule(p, vec3( 0.10, 0.90, -0.45), vec3( 0.10, 0.84, -0.45), 0.055, opening);

    float white = min(wl, wr);

    float bl = sdBlinkCapsule(p, vec3(-0.10, 0.885, -0.40), vec3(-0.10, 0.835, -0.40), 0.028, opening);

    float br = sdBlinkCapsule(p, vec3( 0.10, 0.885, -0.40), vec3( 0.10, 0.835, -0.40), 0.028, opening);

    float black = min(bl, br);

    vec4 res = vec4(white, vec3(1.0));

    if (black < res.x) {
        res = vec4(black, vec3(0.0));
    }

    return res;
}

vec4 sdMonster(vec3 p)
{
    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    p -= vec3(0.0, 0.08, 0.0);

    vec4 res = sdBody(p);

    vec4 eye = sdEye(p);
    if (eye.x < res.x) {
        res = eye;
    }

    return res;
}


vec4 sdTotal(vec3 p)
{
    vec4 res = sdMonster(p);


    float dist = sdPlane(p);
    if (dist < res.x) {
        res = vec4(dist, vec3(0.83, 0.76, 0.87));
    }

    return res;
}

// see https://iquilezles.org/articles/normalsSDF/
vec3 calcNormal( in vec3 p ) // for function f(p)
{
    const float eps = 0.0001; // or some other value
    const vec2 h = vec2(eps,0);
    return normalize( vec3(sdTotal(p+h.xyy).x - sdTotal(p-h.xyy).x,
    sdTotal(p+h.yxy).x - sdTotal(p-h.yxy).x,
    sdTotal(p+h.yyx).x - sdTotal(p-h.yyx).x ) );
}


vec4 raycast(vec3 ray_origin, vec3 ray_direction)
{

    float EPS = 1e-3;


    // p = ray_origin + t * ray_direction;

    float t = 0.0;

    for (int iter = 0; iter < 200; ++iter) {
        vec4 res = sdTotal(ray_origin + t*ray_direction);
        t += res.x;
        if (t > 100.0)
            break;
        if (res.x < EPS) {
            return vec4(t, res.yzw);
        }
    }

    return vec4(1e10, vec3(0.0, 0.0, 0.0));
}


float shading(vec3 p, vec3 light_source, vec3 normal)
{
    vec3 light_dir = normalize(light_source - p);

    return max(dot(light_dir, normal), 0.0);
}

// phong model, see https://en.wikibooks.org/wiki/GLSL_Programming/GLUT/Specular_Highlights
float specular(vec3 p, vec3 light_source, vec3 N, vec3 camera_center, float shinyness)
{
    vec3 L = normalize(p - light_source);
    vec3 R = reflect(L, N);

    vec3 V = normalize(camera_center - p);

    return pow(max(dot(R, V), 0.0), shinyness);
}


float castShadow(vec3 p, vec3 light_source, vec3 normal)
{
    vec3 origin = p + normal * 0.003;

    vec3 light_dir = normalize(light_source - origin);
    float maxDist = length(light_source - origin);

    float shadow = 1.0;
    float t = 0.003;

    for (int i = 0; i < 96; ++i)
    {
        float d = sdTotal(origin + t * light_dir).x;

        if (d < 0.001)
            return 0.0;

        shadow = min(shadow, 16.0 * d / t);

        t += d;

        if (t >= maxDist)
            break;
    }

    return clamp(shadow, 0.0, 1.0);
}

vec3 backgroundColor(vec3 ray_direction)
{
    vec3 horizon = vec3(0.91, 0.88, 0.96);
    vec3 sky = vec3(0.71, 0.65, 0.87);

    float h = clamp(ray_direction.y * 2.0, 0.0, 1.0);

    return mix(horizon, sky, h);
}


void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = fragCoord/iResolution.y;

    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);


    vec3 ray_origin = vec3(0.0, 0.62, 1.25);
    vec3 ray_direction = normalize(vec3(uv - 0.5*wh, -1.0));

    vec4 res = raycast(ray_origin, ray_direction);

    if (res.x > 100.0)
    {
        fragColor = vec4(backgroundColor(ray_direction), 1.0);
        return;
    }

    vec3 col = res.yzw;


    vec3 surface_point = ray_origin + res.x*ray_direction;
    vec3 normal = calcNormal(surface_point);

    if (normal.y > 0.95)
    {
        float pattern = 0.5 + 0.5 * sin(8.0 * surface_point.x) * sin(8.0 * surface_point.z);
        col *= 0.96 + 0.04 * pattern;
    }

    vec3 light_source = vec3(-2.0, 4.0, 3.0);

    float diffuse = shading(surface_point, light_source, normal);

    float shadow = castShadow(surface_point, light_source, normal);

    float ambient = 0.35;

    col *= ambient + 0.65 * diffuse * shadow;

    float spec = specular(surface_point, light_source, normal, ray_origin, 30.0);

    col += vec3(1.0) * spec * shadow * 0.16 * step(0.0001, diffuse);

    float fog = smoothstep(3.0, 10.0, res.x);

    col = mix(col, backgroundColor(ray_direction), fog);

    vec2 screen = fragCoord / iResolution.xy;

    float vignette = 1.0 - 0.12 * dot(screen - 0.5, screen - 0.5);

    col *= vignette;

    fragColor = vec4(col, 1.0);
}