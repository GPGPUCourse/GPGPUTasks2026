// возвращает расстояние до сферы
float sdSphere(vec3 p, float r)
{
    return length(p) - r;
}

// возвращает расстояние до плоскости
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

float sdRoundCone( vec3 p, float r1, float r2, float h )
{
  float b = (r1-r2)/h;
  float a = sqrt(1.0-b*b);

  vec2 q = vec2( length(p.xz), p.y );
  float k = dot(q,vec2(-b,a));
  if( k<0.0 ) return length(q) - r1;
  if( k>a*h ) return length(q-vec2(0.0,h)) - r2;
  return dot(q, vec2(a,b) ) - r1;
}

float sdVerticalCapsule( vec3 p, float h, float r )
{
  p.y -= clamp( p.y, 0.0, h );
  return length( p ) - r;
}

float sdCapsule( vec3 p, vec3 a, vec3 b, float r )
{
  vec3 pa = p - a, ba = b - a;
  float h = clamp( dot(pa,ba)/dot(ba,ba), 0.0, 1.0 );
  return length( pa - ba*h ) - r;
}

// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
vec4 sdBody(vec3 p)
{
    float d = 1e10;

    // тело без рук и ног (груша)
    d = sdRoundCone(p - vec3(0.0, 0.35, -0.7), 0.35, 0.26, 0.35);

    // ножки
    d = min(d, sdVerticalCapsule(p - vec3(-0.1, 0, -0.7), 0.05, 0.06));
    d = min(d, sdVerticalCapsule(p - vec3(0.1, 0, -0.7), 0.05, 0.06));

    // ручки
    float shift_end_of_hand = -0.12 * lazycos(iTime * 3.0);
    d = min(d, sdCapsule(p, vec3(-0.3, 0.42, -0.7), vec3(-0.42, 0.42 + shift_end_of_hand, -0.7), 0.05));
    d = min(d, sdCapsule(p, vec3(0.3, 0.42, -0.7), vec3(0.42, 0.3, -0.7), 0.05));

    // return distance and color
    return vec4(d, vec3(0.0, 1.0, 0.0));
}

vec4 sdEye(vec3 p)
{

    float d = 1e10;
    d = sdSphere((p - vec3(0.0, 0.67, -0.55)), 0.19);

    vec3 colour = vec3(1.0, 1.0, 1.0); // белый
    if (p.z >= -0.371) {
        colour = vec3(0.0, 0.0, 0.0); // черный
    } else if (p.z >= -0.39) {
        colour = vec3(119.0/256.0,221.0/256.0,231.0/256.0); // бирюзовый
    }

    return vec4(d, colour);
}

vec4 sdMonster(vec3 p)
{
    vec2 cell = round(p.xz / 2.0);
    p.xz -= 2.0 * cell;

    // при рисовании сложного объекта из нескольких SDF, удобно на верхнем уровне
    // модифицировать p, чтобы двигать объект как целое
    p -= vec3(0.0, 0.08, 0.0);

    vec4 res = sdBody(p);
    float colour_shift = cell.x + cell.y;
    res.yzw = vec3(
        mod(128.0 + 50.0 * colour_shift, 256.0) / 256.0,
        mod(256.0 + 100.0 * colour_shift, 256.0) / 256.0,
        mod(64.0 + 192.0 * colour_shift, 256.0) / 256.0
    );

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
        res = vec4(dist, vec3(0.0, 1.0, 0.0));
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
        // sdTotal -- расстояние для ближайшего объекта в сцене
        vec4 res = sdTotal(ray_origin + t*ray_direction);
        t += res.x;
        if (res.x < EPS) {
            return vec4(t, res.yzw);
        }
    }

    return vec4(1e10, vec3(135.0/255.0, 206.0/255.0, 235.0/255.0));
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

// fragCoord - координаты пикселя
// fragColor - цвет пикселя
// iResolution - разрешение экрана, напр (1920, 1080)
void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    // нормализуем координату пикселя к экрану
    // обращаем внимание, что x, ширине, получится не от 0 до 1, а от 0 до 1.177
    // это нужно, чтобы объекты не растягивались, а сохраняли пропорции
    vec2 uv = fragCoord/iResolution.y;

    // нормализованный размер экрана (то же самое, что iResolution / iResolution.y)
    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);


    // точка камеры в пространстве
    vec3 ray_origin = vec3(0.0, 1.3, 0.5) + vec3(-0.45,0.0,-0.1)*iTime;
    // 0.5 * wh -- центр экрана, uv - 0.5*wh -- смещение пикселя относительно центра экрана
    // добавили -1 в z-координату -- так пустили луч 
    vec3 ray_direction = normalize(vec3(uv - 0.5*wh, -1.0) + vec3(-0.45,0.0,-0.0));

    // пересечение луча со сценой
    vec4 res = raycast(ray_origin, ray_direction);


    vec3 col = res.yzw;

    if (res.x > 1e9) {
        fragColor = vec4(col, 1.0);
        return;
    }



    // точка на поверхности сцены
    vec3 surface_point = ray_origin + res.x*ray_direction;
    // нормаль к поверхности сцены в точке surface_point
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