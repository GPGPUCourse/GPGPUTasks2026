// sphere with center in (0, 0, 0)
float sdSphere(vec3 p, float r)
{
    return length(p) - r;
}

vec4 qsqr( in vec4 a ) // square a quaterion
{
    return vec4( a.x*a.x - a.y*a.y - a.z*a.z - a.w*a.w,
                 2.0*a.x*a.y,
                 2.0*a.x*a.z,
                 2.0*a.x*a.w );
}

vec4 cmp(vec4 a, vec4 b) {
    if (a.x <= b.x) return a;
    return b;
}

// косинус который пропускает некоторые периоды, удобно чтобы махать ручкой не все время
float lazycos(float angle, int sleep, int repeat)
{
    int nsleep = sleep;

    int iperiod = int(angle / 6.28318530718) % nsleep;
    if (iperiod < repeat) {
        return cos(angle);
    }

    return 1.0;
}

vec3 rotate(vec3 p, float alpha) {
    vec3 q = p;
    p.x = q.x * cos(alpha) - q.y * sin(alpha);
    p.y = q.x * sin(alpha) + q.y * cos(alpha);
    return p;
}

vec3 rotateXZ(vec3 p, float alpha) {
    vec3 q = p;
    p.x = q.x * cos(alpha) - q.z * sin(alpha);
    p.z = q.x * sin(alpha) + q.z * cos(alpha);
    return p;
}
vec3 rotateYZ(vec3 p, float alpha) {
    vec3 q = p;
    p.y = q.y * cos(alpha) - q.z * sin(alpha);
    p.z = q.y * sin(alpha) + q.z * cos(alpha);
    return p;
}

vec3 rotateAxis(vec3 p, float alpha, vec3 axis) {
    vec3 q = p;
    p.x = q.x * cos(alpha) - q.z * sin(alpha);
    p.z = q.x * sin(alpha) + q.z * cos(alpha);
    return p;
}
// XZ plane
float sdPlane(vec3 p)
{
    return p.y;
}
float sdMonsterLeftHand( vec3 p, float h, float r, float t )
{
  //t = 1.0 - abs(fract(t) - 0.5) * 2.0;
  t = 1.0 - (lazycos(8.0 * t, 16, 3) + 1.0) / 2.0;
  p = rotate(p, 3.14 + 3.14 / 6.0 + 3.14 / 1.5 * t);
  p.y -= clamp( p.y/1.4, 0.0, h );
  
  return length( p ) - r;
}

float sdMonsterRightHand( vec3 p, float h, float r, float t)
{
  
  
  t = 1.0 - (lazycos(8.0 * t, 8, 1) + 1.0) / 2.0;
  
  p = rotateYZ(p, 3.14 + 3.14 / 2.0 * t);
  p = rotate(p, 3.14 / 6.0 - 1.0 * t);
  
  p.y -= clamp( p.y/1.4, 0.0, h );
  
  return length( p ) - r;
}

float sdMonsterLeg( vec3 p, float h, float r)
{
  p.y -= clamp( p.y, 0.0, h ); 
  return length( p ) - r;
}

float sdMonsterBody( vec3 p, float h, float r )
{
  p.y -= clamp( p.y / 2.4, 0.0, h );
  
  return length( p ) - r - 0.04;
}

float sdMonsterMouth( vec3 p,  float ra, float rb, float h)
{
    float planeD = p.z;
    vec2 d = vec2( length(p.xz)-ra+rb, abs(p.y) - h + rb );
    return max(planeD, min(max(d.x,d.y),0.0) + length(max(d,0.0)) - rb);  
}



float julia_sdf(vec3 p) {
    vec4 z = vec4(p,0.0);
    float md2 = 1.0;
    float mz2 = dot(z,z);
    float time = iTime * 0.5;
    vec4 c = 0.45 * cos( vec4(0.5,3.9,1.4,1.1) + time*vec4(1.2,1.7,1.3,2.5) ) - vec4(0.3,0.0,0.0,0.0);

    int numIterations = 10;
    for( int i=0; i<numIterations; i++ )
    {
        md2 *= 4.0*mz2;
        z = qsqr(z) + c;
        mz2 = dot(z, z);
        if(mz2>4.0) break;
    }
    return 0.25*sqrt(mz2/md2)*log(mz2);
}

vec3 mandelbrot_step(vec3 w) {
    float wr = sqrt(dot(w,w));
    float wo = acos(w.y/wr);
    float wi = atan(w.x,w.z);

    // scale and rotate the point
    wr = pow( wr, 8.0 );
    wo = wo * 8.0;
    wi = wi * 8.0;

    // convert back to cartesian coordinates
    w.x = wr * sin(wo)*sin(wi);
    w.y = wr * cos(wo);
    w.z = wr * sin(wo)*cos(wi);
    return w;
}

float mandelbrot_sdf(vec3 p, out vec4 resColor) {
    p -= vec3(0.0, 0.0, 0.0);
    vec3 w = p;
    float m = dot(w,w);

    vec4 trap = vec4(abs(w),m);
	float dz = 1.0;
    
	for( int i=0; i < 3; i++ )
    {

		dz = 8.0*pow(m,3.5)*dz + 1.0;
              
        w = p + mandelbrot_step(w);    
        
        trap = min( trap, vec4(abs(w),m) );

        m = dot(w,w);
		if( m > 256.0 )
            break;
    }
    resColor = vec4(m,trap.yzw);
    //if (abs(p.x) > 5.0 || abs(p.y) > 5.0) return 1e10;
    if (abs(p.z) > 2.0 || abs(p.x) > 2.2 || abs(p.y) > 2.5) return 1.0;
    

    // distance estimation (through the Hubbard-Douady potential)
    return 0.25*log(m)*sqrt(m)/dz;
}

// возможно, для конструирования тела пригодятся какие-то примитивы из набора https://iquilezles.org/articles/distfunctions/
// способ сделать гладкий переход между примитивами: https://iquilezles.org/articles/smin/
vec4 sdBody(vec3 p)
{
    float d = 1e10;

    // TODO
    d = sdMonsterBody(p - vec3(0.0, 0.35, 0.0), 0.2, 0.2);
    d = min(d, sdMonsterLeftHand(p - vec3(-0.2, 0.4, 0.05), 0.3, 0.06, iTime));
    d = min(d, sdMonsterRightHand(p - vec3(0.2, 0.4, 0.05), 0.3, 0.06, iTime));
    d = min(d, sdMonsterLeg(p - vec3(0.07, 0.1, 0.0), 0.1, 0.05));
    d = min(d, sdMonsterLeg(p - vec3(-0.07, 0.1, 0.0), 0.1, 0.05));
      

    // return distance and color
    return vec4(d, vec3(0.3, 1.0, 0.2));
}

vec4 sdEye(vec3 p)
{
    float r = 0.11;
    float t = 1.0 - (lazycos(2.0 * iTime, 4, 1) + 1.0) / 2.0;
    p = rotateYZ(p, -0.15 + 0.25 * pow(t, 0.2));
    p = rotateXZ(p, 0.3 * pow(t, 0.2));
    float d = sdSphere(p, r);
    vec4 res = vec4(d, vec3(0.9));
    if (p.z > 0.8 * r)
        res.yzw = vec3(0.2, 0.55, 0.9);
    if (p.z > 0.92 * r)
        res.yzw = vec3(0.1);
    return res;
}


vec4 sdMonster(vec3 p)
{
    vec4 res = sdBody(p);

    vec4 eye = sdEye(p - vec3(0.0, 0.6, 0.15));
    if (eye.x < res.x) {
        res = eye;
    }
    
    res = cmp(res, vec4(sdMonsterMouth(rotateYZ(p, 3.14/2.) - vec3(0.0, -0.14, 0.45), 0.07, 0.01, 0.1), vec3(0.2, 0.3, 0.2)));

    return res;
}

float sdRoundBox( vec3 p, vec3 b, float r )
{
  vec3 q = abs(p) - b + r;
  return length(max(q,0.0)) + min(max(q.x,max(q.y,q.z)),0.0) - r;
}

vec4 sdTree(vec3 p) {
    float d = sdRoundBox(p, vec3(0.25, 2.0, 0.25), 0.1);
    vec4 trunk = vec4(d, 0.5, 0.4, 0.1);
    
    vec4 leafs = vec4(sdRoundBox(p - vec3(0.0, 1.6, 0.0), vec3(0.8, 0.4, 0.8), 0.1),
                    0.2, 0.7, 0.2
    );
    vec4 leafsTop = vec4(sdRoundBox(p - vec3(0.0, 2.2, 0.0), vec3(0.4, 0.2, 0.4), 0.1),
                    0.2, 0.7, 0.2
    );
    return cmp(cmp(trunk, leafs), leafsTop);
}


vec4 sdTotal(vec3 p)
{
    p = rotateXZ(p, 6.28 * -0.1);
    vec4 res = sdMonster(p - vec3(0.0, -0.2, -0.5));
    //float d = julia_sdf(p * 6.0 - vec3(0.0, 1.0, 0.0)) / 16.0;
    res = cmp(res, sdTree(p - vec3(0.25, -0.4, -1.6)));
    vec4 tra;
    float t = 1.0 - (lazycos(2.0 * iTime, 2, 1) + 1.0) / 2.0;
    float d = mandelbrot_sdf(rotateXZ(rotate(p - vec3(-0.1, 0.0, -0.15), 0.2),  6.28 * t) * 5.0 , tra) / 8.0;
    vec3 col = vec3(0.01);
    col = mix( col, vec3(0.10,0.20,0.30), clamp(tra.y,0.0,1.0) );
    col = mix( col, vec3(0.02,0.10,0.30), clamp(tra.z*tra.z,0.0,1.0) );
    col = mix( col, vec3(0.30,0.10,0.02), clamp(pow(tra.w,6.0),0.0,1.0) );
    col = pow(col, vec3(1./1.2));
    vec4 resFractal = vec4(d, sqrt(col) * 1.5); 
    res = cmp(res, resFractal);
    
    //float dist = sdPlane(p - vec3(0.0, -0.5, 0.0));
    vec4 ground = vec4(sdRoundBox(p - vec3(-3., -0.5, -4.2), vec3(4.5, .2, 4.5), 0.03), vec3(0.6, 0.75, 0.2));
    return cmp(res, ground);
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

    float EPS = 1e-4;


    // p = ray_origin + t * ray_direction;
   

    float t = 0.01;

    for (int iter = 0; iter < 200; ++iter) {
        vec4 res = sdTotal(ray_origin + t*ray_direction);
        t += res.x;
        if (res.x < EPS) {
            return vec4(t, res.yzw);
        }
    }
    
    vec3 col = ray_direction + vec3(1.0, 1.0, 0.0);
    return vec4(1e10, vec3(pow((col.y + col.x) * 1.5, 0.5), pow((1.0 + col.x) / 1.8, 1.0) , pow(col.y + 0.1, 2.5)));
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

    return 0.5 * pow(max(dot(R, V), 0.0), shinyness);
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
    vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;

    vec2 wh = vec2(iResolution.x / iResolution.y, 1.0);
    
    float time = 0.5 * iTime;
    // camera
	float r = 1.5+0.15*cos(0.0+0.29*time);
	vec3 ro = vec3(0.0, 0.5, 0.8);
	vec3 ta = vec3(0.2, 0.5, -1.0);
    float cr = 0.0;
    
   

    vec3 ray_origin = ro;
    vec3 ray_direction = vec3((uv - ro.xy), -1.0);


    vec4 res = raycast(ray_origin, ray_direction);



    vec3 col = res.yzw;


    vec3 surface_point = ray_origin + res.x*ray_direction;
    vec3 normal = calcNormal(surface_point);

    vec3 light_source = vec3(1.0 + 2.5*sin(iTime), 10.0, 10.0);

    float shad = shading(surface_point, light_source, normal);
    shad = min(shad, castShadow(surface_point + .01 * normal, light_source));
    col *= shad;

    float spec = specular(surface_point, light_source, normal, ray_origin, 50.0);
    col += vec3(1.0, 1.0, 1.0) * spec;

    // Output to screen
    fragColor = vec4(col, 1.0);
}
