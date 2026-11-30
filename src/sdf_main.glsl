
// sphere with center in (0, 0, 0)
float sdSphere(vec3 p, float r)
{
    return length(p) - r;
}

float sdDisk(vec3 p, float r, float h)
{
    vec2 d = vec2(length(p.xy) - r, abs(p.z) - h);

    return min(max(d.x, d.y), 0.0) +
           length(max(d, vec2(0.0)));
}

float smin(float a, float b, float k)
{
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// XZ plane
float sdPlane(vec3 p)
{
    return p.y;
}

vec3 rotateZ(vec3 p, float angle)
{
    float c = cos(angle);
    float s = sin(angle);

    return vec3(
        c * p.x - s * p.y,
        s * p.x + c * p.y,
        p.z
    );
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

vec4 sdBody(vec3 p)
{
    float d2 = sdSphere((p - vec3(0.0, 0.80, -0.7)), 0.25);
    float d1 = sdSphere((p - vec3(0.0, 0.50, -0.7)), 0.35);
    float d = smin(d1, d2, 0.15);

    // return distance and color
    return vec4(d, vec3(0.0, 0.7, 0.0));
}

vec3 rotateX(vec3 p, float angle)
{
    float c = cos(angle);
    float s = sin(angle);

    return vec3(
        p.x,
        c * p.y - s * p.z,
        s * p.y + c * p.z
    );
}

vec4 sdRoundPanel(vec3 p, float s, float r, vec3 center, float gradus)
{
    float angle = radians(gradus);
    
    vec3 q = p - center;

    q = rotateX(q, -angle);

    float d = sdDisk(q, r, s);

    return vec4(d, vec3(0.4029, 0.2495, 0.0642));
}

vec4 sdHad(vec3 p) {
    vec3 center1 = vec3(0.0, 0.8, -0.8);
    vec3 center2 = vec3(0.0, 1.2, -0.85);
    vec4 d1 = sdRoundPanel(p, 0.01, 0.4, center1, 70.0);
    vec4 d2 = sdRoundPanel(p, 0.4, 0.25, center2, 65.0);
    if (d2.x < d1.x) {
        d1.x = d2.x;
    }
    
    return d1;
}

vec4 sdEye(vec3 p)
{
    float d = sdSphere((p - vec3(0.0, 0.75, -0.55)), 0.17);
    float dz = sdSphere((p - vec3(0.0, 0.75, -0.45)), 0.08);
    vec3 color = vec3(1.0, 1.0, 1.0);
    
    if (dz < d) {
        d = dz;
        color = vec3(0.0, 0.0, 1.0);
    }
    
    return vec4(d, color);
}

vec4 sdLegs(vec3 p)
{
    vec2 leg1 = vec2(0.0);
    vec2 leg2 = vec2(0.0);
    leg1.x = sdSphere((p - vec3(-0.15, 0.0, -0.65)), 0.07);
    leg1.y = sdSphere((p - vec3(-0.15, 0.2, -0.65)), 0.11);
    leg2.x = sdSphere((p - vec3(0.15, 0.0, -0.65)), 0.07);
    leg2.y = sdSphere((p - vec3(0.15, 0.2, -0.65)), 0.11);

    float d1 = smin(leg1.x, leg1.y, 0.19);
    float d2 = smin(leg2.x, leg2.y, 0.19);

    return vec4(min(d1, d2), vec3(0.0, 1.0, 0.0));
}

vec4 sdArms(vec3 p)
{
    vec2 arm1 = vec2(0.0);
    vec2 arm2 = vec2(0.0);

    arm1.x = sdSphere(p - vec3(-0.29, 0.50, -0.7), 0.12);
    arm1.y = sdSphere(p - vec3(-0.43, 0.35, -0.7), 0.09);

    float d1 = smin(arm1.x, arm1.y, 0.15);

    vec3 pivot = vec3(0.29, 0.50, -0.7);

    float angle = 0.7 * (1.0 - lazycos(iTime * 4.0));
    vec3 q = p - pivot;
    q = rotateZ(q, -angle);
    q += pivot;

    arm2.x = sdSphere(q - vec3(0.29, 0.50, -0.7), 0.12);
    arm2.y = sdSphere(q - vec3(0.43, 0.35, -0.7), 0.09);

    float d2 = smin(arm2.x, arm2.y, 0.15);

    return vec4(min(d1, d2), vec3(0.0, 1.0, 0.0));
}

vec4 sdMonster(vec3 p)
{
    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    p -= vec3(0.0, 0.08, 0.0);

    vec4 res = sdBody(p);
    vec4 legs = sdLegs(p);
    
    res.x = smin(res.x, legs.x, 0.05);
    
    vec4 arms = sdArms(p);
    res.x = smin(res.x, arms.x, 0.06);
    
    vec4 had = sdHad(p);
    if (had.x < res.x) {
        res = had;
    }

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
        res = vec4(dist, vec3(0.5, 0.0, 0.0));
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
        if (res.x < EPS) {
            return vec4(t, res.yzw);
        }
    }

    return vec4(1e10, vec3(0.3, 0.9, 0.9));
}


float shading(vec3 p, vec3 light_source, vec3 normal)
{

    vec3 light_dir = normalize(light_source - p);

    float shading = dot(light_dir, normal);

    return clamp(shading, 0.5, 1.0);

}

// phong model, see https://en.wikibooks.org/wiki/GLSL_Programming/GLUT/Specular_Highlights
float specular(vec3 p, vec3 light_source, vec3 N, vec3 camera_center, float shinyness)
{
    vec3 L = normalize(p - light_source);
    vec3 R = reflect(L, N);

    vec3 V = normalize(camera_center - p);

    return pow(max(dot(R, V), 0.0), shinyness);
}


float castShadow(vec3 p, vec3 light_source)
{

    vec3 light_dir = p - light_source;

    float target_dist = length(light_dir);


    if (raycast(light_source, normalize(light_dir)).x + 0.001 < target_dist) {
        return 0.5;
    }

    return 1.0;
}


void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = fragCoord/iResolution.y;

    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);


    vec3 ray_origin = vec3(0.0, 0.5, 1.0);
    vec3 ray_direction = normalize(vec3(uv - 0.5*wh, -1.0));


    vec4 res = raycast(ray_origin, ray_direction);



    vec3 col = res.yzw;


    vec3 surface_point = ray_origin + res.x*ray_direction;
    vec3 normal = calcNormal(surface_point);

    vec3 light_source = vec3(1.0 + 2.5*sin(iTime), 10.0, 10.0);

    float shad = shading(surface_point, light_source, normal);
    shad = min(shad, castShadow(surface_point, light_source));
    col *= shad;

    float spec = specular(surface_point, light_source, normal, ray_origin, 30.0);
    col += vec3(1.0, 1.0, 1.0) * spec;



    // Output to screen
    fragColor = vec4(col, 1.0);
}