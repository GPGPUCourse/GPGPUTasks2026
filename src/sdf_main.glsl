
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

float sdEgg(vec3 p, float he, float ra, float rb, float bu)
{
    float r = 0.5 * (he + ra + rb) / bu;
    float da = r - ra;
    float db = r - rb;
    float y = (db*db - da*da - he*he) / (2.0 * he);
    float x = sqrt(da*da - y*y);

    vec2 q = vec2(length(p.xz), p.y);

    float k = q.y*x - q.x*y;
    if (k > 0.0 && k < he * (q.x + x))
        return length(q + vec2(x, y)) - r;

    return min(length(q) - ra,
               length(q - vec2(0.0, he)) - rb);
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


// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
vec4 sdBody(vec3 p)
{
    float d = 1e10;


    d = sdEgg(p - vec3(0.0, 0.35, -0.7), 0.3, 0.35, 0.25, 0.5);

    return vec4(d, vec3(0.0, 1.0, 0.0));
}

vec4 sdEye(vec3 p)
{
    float d = 1e10;
    float d2 = 1e10;
    float d3 = 1e10;
    d = sdSphere(p - vec3(0.0, 0.65, -0.48), 0.15);
    d2 = sdSphere(p - vec3(0.0, 0.65, -0.3), 0.05);
    d3 = sdSphere(p - vec3(0.0, 0.65, -0.37), 0.08);
    if (d3 < d2 && d3 < d) {
    return vec4(d3, vec3(0.0, 0.0, 1.0));
    } else
    if (d2 < d) {
            return vec4(d2, vec3(0.0, 0.0, 0.0));

    } else {
       return vec4(d, vec3(1.0, 1.0, 1.0));

    }

}

vec4 leftLeg( vec3 p)
{
    vec3 a = vec3(-0.15, 0.02, -0.55);
    vec3 b = vec3(-0.15, 0.3, -0.55);
    float r = 0.08;

  vec3 pa = p - a, ba = b - a;
  float h = clamp( dot(pa,ba)/dot(ba,ba), 0.0, 1.0 );
  return vec4(length( pa - ba*h ) - r, vec3(0.0, 1.0, 0.0));
}

vec4 rightLeg( vec3 p)
{
    vec3 a = vec3(0.15, 0.02, -0.55);
    vec3 b = vec3(0.15, 0.3, -0.55);
    float r = 0.08;

  vec3 pa = p - a, ba = b - a;
  float h = clamp( dot(pa,ba)/dot(ba,ba), 0.0, 1.0 );
  return vec4(length( pa - ba*h ) - r, vec3(0.0, 1.0, 0.0));
}

vec4 rightArm( vec3 p)
{
    vec3 b = vec3(0.25, 0.5, -0.55);
    float r = 0.08;

    // y from 0.3 to 0.7
    float rad = 0.2;
    float y = 0.5 + rad * cos(iTime * 5.0);
    float z = -0.55 + sqrt(rad * rad - (y - 0.5) * (y - 0.5));
    
    vec3 a = vec3(0.4, y, z);

  vec3 pa = p - a, ba = b - a;
  float h = clamp( dot(pa,ba)/dot(ba,ba), 0.0, 1.0 );
  return vec4(length( pa - ba*h ) - r, vec3(0.0, 1.0, 0.0));
}


vec4 leftArm( vec3 p)
{
    vec3 a = vec3(-0.4, 0.3, -0.55);
    vec3 b = vec3(-0.25, 0.5, -0.55);
    float r = 0.08;

  vec3 pa = p - a, ba = b - a;
  float h = clamp( dot(pa,ba)/dot(ba,ba), 0.0, 1.0 );
  return vec4(length( pa - ba*h ) - r, vec3(0.0, 1.0, 0.0));
}



vec4 sdMonster(vec3 p)
{
    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    p -= vec3(0.0, 0.1 , 0.0);

    vec4 res = sdBody(p);

    vec4 eye = sdEye(p);
    vec4 leftleg = leftLeg(p);
        vec4 rightleg = rightLeg(p);
        vec4 rightArm = rightArm(p);
        vec4 leftArm = leftArm(p);

    if (eye.x < res.x) {
        res = eye;
    }
    if (leftleg.x < res.x) {
        res = leftleg;
    }
    if (rightleg.x < res.x) {
        res = rightleg;
    }
    if (rightArm.x < res.x) {
        res = rightArm;
    }
        if (leftArm.x < res.x) {
        res = leftArm;
    }
    return res;
}


vec4 sdTotal(vec3 p)
{
    vec4 res = sdMonster(p);


    float dist = sdPlane(p);
    if (dist < res.x) {
        res = vec4(dist, vec3(1.0, 0.0, 0.0));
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

    return vec4(1e10, vec3(0.0, 0.0, 0.0));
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
