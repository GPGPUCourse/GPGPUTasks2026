struct SdfObject
{
    float distance;
    vec4 color;
};

const vec4 NoneColor = vec4(0.0);

SdfObject object(float distance, vec4 color)
{
    return SdfObject(distance, color);
}


SdfObject object(float distance)
{
    return object(distance, NoneColor);
}

SdfObject object(SdfObject value, vec4 color)
{
    if (value.color.a == 0.0) {
        value.color = color;
    }

    return value;
}

SdfObject object(SdfObject value)
{
    return value;
}

float repeatAxis(float p, float spacing)
{
    if (spacing == 0.0) {
        return p;
    }

    spacing = abs(spacing);

    return mod(p + 0.5 * spacing, spacing)
         - 0.5 * spacing;
}

float repeatAxis(float p, float spacing, float count)
{
    if (spacing == 0.0) {
        return p;
    }

    spacing = abs(spacing);
    count = max(floor(count), 1.0);


    float first = -0.5 * (count - 1.0);


    float index = floor(p / spacing - first + 0.5);
    index = clamp(index, 0.0, count - 1.0);

    return p - (first + index) * spacing;
}

vec3 repeatSpace(vec3 p, vec3 spacing)
{
    return vec3(
        repeatAxis(p.x, spacing.x),
        repeatAxis(p.y, spacing.y),
        repeatAxis(p.z, spacing.z)
    );
}

vec3 repeatSpace(vec3 p, vec3 spacing, vec3 count)
{
    return vec3(
        repeatAxis(p.x, spacing.x, count.x),
        repeatAxis(p.y, spacing.y, count.y),
        repeatAxis(p.z, spacing.z, count.z)
    );
}

vec3 repeatAroundY(vec3 p, float count)
{
    count = max(floor(count), 1.0);
    if (count == 1.0 || dot(p.xz, p.xz) == 0.0) {
        return p;
    }

    const float TAU = 6.28318530718;
    float sectorAngle = TAU / count;
    float angle = atan(p.z, p.x);
    float sector = floor(angle / sectorAngle + 0.5);
    float rotation = sector * sectorAngle;

    float c = cos(rotation);
    float s = sin(rotation);

    return vec3(
         c * p.x + s * p.z,
         p.y,
        -s * p.x + c * p.z
    );
}

vec3 rotate(vec3 p, vec3 angles)
{
    vec3 c = cos(angles);
    vec3 s = sin(angles);


    p.xy = vec2(
        c.z * p.x + s.z * p.y,
       -s.z * p.x + c.z * p.y
    );


    p.xz = vec2(
        c.y * p.x - s.y * p.z,
        s.y * p.x + c.y * p.z
    );


    p.yz = vec2(
        c.x * p.y + s.x * p.z,
       -s.x * p.y + c.x * p.z
    );

    return p;
}

vec3 scaling(vec3 p, float factor)
{
    return p / factor;
}

SdfObject scaling(SdfObject value, float factor)
{
    value.distance *= factor;
    return value;
}

vec3 bend(vec3 p, float radius)
{

    if (radius == 0.0) {
        return p;
    }

    float r = abs(radius);
    float side = sign(radius);


    vec2 q = vec2(p.x, r - side * p.y);

    float radialDistance = length(q);


    float angle = 0.0;
    if (radialDistance > 0.0) {
        angle = atan(q.x, q.y);
    }

    return vec3(
        r * angle,
        side * (r - radialDistance),
        p.z
    );
}


SdfObject unite(SdfObject a, SdfObject b)
{
    if (a.distance < b.distance) {
        return a;
    }

    return b;
}

SdfObject intersect(SdfObject a, SdfObject b)
{
    if (a.distance > b.distance) {
        return a;
    }

    return b;
}

SdfObject subtract(SdfObject a, SdfObject b)
{
    b.distance = -b.distance;

    return intersect(a, b);
}

void add(inout SdfObject scene, SdfObject part)
{
    scene = unite(scene, part);
}

float sdSphere(vec3 p, float radius)
{
    return length(p) - radius;
}

float sdPlane(vec3 p)
{
    return p.y;
}



float sdCylinder(vec3 p, float radius, float height)
{
    vec2 d = vec2(
        length(p.xz) - radius,
        abs(p.y) - height * 0.5
    );

    return min(max(d.x, d.y), 0.0)
         + length(max(d, 0.0));
}

SdfObject sdRing(
    vec3 p,
    float outerRadius,
    float innerRadius,
    float height
)
{
    float middleRadius = 0.5 * (outerRadius + innerRadius);
    float halfWidth = 0.5 * (outerRadius - innerRadius);

    vec2 d = vec2(
        abs(length(p.xz) - middleRadius) - halfWidth,
        abs(p.y) - height * 0.5
    );

    float distance = length(max(d, 0.0))
                   + min(max(d.x, d.y), 0.0);

    return object(distance);
}





SdfObject sdEye(vec3 p)
{
    SdfObject result = object(1e10);

    add(result, subtract(

        object(
            sdSphere(p - vec3(0.0, 0.0, 0.0), 1.0),
            vec4(1.0)
        ), 

        object(
            sdSphere(p - vec3(1.5, 0.0, 0.0), 0.8),
            vec4(1.0, 1.0, 0.8, 1.0)
        )
    ));
    add(result, object(
        sdSphere(p - vec3(0.8, 0.0, 0.0), 0.15),
        vec4(0.1, 0.1, 0.1, 1.0)
    ));

    return result;
}

SdfObject sdEyeRing(vec3 p)
{
    const float OUTER_RADIUS = 21.0;
    const float INNER_RADIUS = 20.0;
    const float HEIGHT = 2.0;
    const float EYE_COUNT = 30.0;

    float eyeRadius = 0.5 * (OUTER_RADIUS + INNER_RADIUS);

    SdfObject result = object(
        sdRing(p, OUTER_RADIUS, INNER_RADIUS, HEIGHT),
        vec4(1.0, 1.0, 0.4, 1.0)
    );

    vec3 q = repeatAroundY(p, EYE_COUNT);
    q -= vec3(eyeRadius, 0.0, 0.0);

    add(result, object(sdEye(q)));
    return result;
}

SdfObject buildScene(vec3 p)
{
    SdfObject scene = object(1e10);

    add(scene, object(
        sdPlane(p),
        vec4(0.4, 0.1, 0.1, 1.0)
    ));

    vec3 center = vec3(0.0, 20.0, 0.0);
    float eyeScale = 4.0;

    add(scene, scaling(
        sdEye(scaling(p - center, eyeScale)),
        eyeScale
    ));


    float ringScale1 = 1.0;
    float ringScale2 = 24.0 / 21.0;
    float ringScale3 = 27.0 / 21.0;

    vec3 q1 = rotate(p - center, radians(vec3(20.0, 0.0, 0.0)));
    add(scene, scaling(
        sdEyeRing(scaling(q1, ringScale1)),
        ringScale1
    ));

    vec3 q2 = rotate(p - center, radians(vec3(0.0, 0.0, 10.0)));
    add(scene, scaling(
        sdEyeRing(scaling(q2, ringScale2)),
        ringScale2
    ));

    vec3 q3 = rotate(p - center, radians(vec3(-30.0, 0.0, 0.0)));
    add(scene, scaling(
        sdEyeRing(scaling(q3, ringScale3)),
        ringScale3
    ));

    return scene;
}


vec4 sdTotal(vec3 p)
{
    SdfObject result = buildScene(p);

    vec3 color = result.color.a > 0.0
        ? result.color.rgb
        : vec3(0.5);

    return vec4(result.distance, color);
}


vec3 calcNormal( in vec3 p )
{
    const float eps = 0.0001;
    const vec2 h = vec2(eps,0);
    return normalize( vec3(sdTotal(p+h.xyy).x - sdTotal(p-h.xyy).x,
    sdTotal(p+h.yxy).x - sdTotal(p-h.yxy).x,
    sdTotal(p+h.yyx).x - sdTotal(p-h.yyx).x ) );
}


vec4 raycast(vec3 ray_origin, vec3 ray_direction)
{
    const float EPS = 1e-3;
    const float MAX_DIST = 100.0;

    float t = 0.0;

    for (int iter = 0; iter < 200; ++iter) {
        if (t > MAX_DIST)
            break;

        vec4 res = sdTotal(ray_origin + t * ray_direction);

        t += res.x;

        if (res.x < EPS) {
            return vec4(t, res.yzw);
        }
    }

    return vec4(1e10, vec3(0.0));
}


float shading(vec3 p, vec3 light_source, vec3 normal)
{

    vec3 light_dir = normalize(light_source - p);

    float shading = dot(light_dir, normal);

    return clamp(shading, 0.5, 1.0);

}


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


void mainImage(out vec4 fragColor, in vec2 fragCoord)
{


    vec3 cameraTarget = vec3(0.0, 20.0, 0.0);
    vec3 cameraStart  = vec3(30.0, 2.0, 25.0);
    float cameraFov   = radians(60.0);


    bool orbitEnabled = true;
    float orbitSpeed = 0.3;

    float angle = orbitEnabled ? iTime * orbitSpeed : 0.0;

    vec3 offset = cameraStart - cameraTarget;

    float c = cos(angle);
    float s = sin(angle);


    offset.xz = vec2(
        c * offset.x + s * offset.z,
    -s * offset.x + c * offset.z
    );

    vec3 cameraPosition = cameraTarget + offset;


    vec3 forward = normalize(cameraTarget - cameraPosition);
    vec3 right   = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up      = cross(right, forward);


    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;


    float focal = 0.5 / tan(0.5 * cameraFov);

    vec3 ray_origin = cameraPosition;
    vec3 ray_direction = normalize(
        right * uv.x +
        up * uv.y +
        forward * focal
    );

    vec4 res = raycast(ray_origin, ray_direction);


    if (res.x > 100.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 col = res.yzw;

    vec3 surface_point = ray_origin + res.x * ray_direction;
    vec3 normal = calcNormal(surface_point);

    vec3 light_source = vec3(
        1.0 + 2.5 * sin(iTime),
        10.0,
        10.0
    );

    float shad = shading(surface_point, light_source, normal);
    shad = min(shad, castShadow(surface_point, light_source));
    col *= shad;

    float spec = specular(
        surface_point,
        light_source,
        normal,
        cameraPosition,
        30.0
    );

    col += vec3(spec);

    fragColor = vec4(col, 1.0);
}