PRIVATE WordView view;

bool view_point(int u, int v, OUT(int) x, OUT(int) y, OUT(float) rest_x, OUT(float) rest_y)
{
    float fx = view.fx + float(u) * view.rest_along_x + float(v) * view.rest_down_x;
    float fy = view.fy + float(u) * view.rest_along_y + float(v) * view.rest_down_y;
    if (view.warp_x != 0.0f || view.warp_y != 0.0f) {
        float f = (float(u) / view.width) * (float(v) / view.height);
        fx += view.warp_x * f;
        fy += view.warp_y * f;
    }
    float whole_x = floor(fx), whole_y = floor(fy);
    rest_x = fx - whole_x;
    rest_y = fy - whole_y;
    x = view.x + u * view.along_x + v * view.down_x + int(whole_x);
    y = view.y + u * view.along_y + v * view.down_y + int(whole_y);
    return x >= 0 && y >= 0 && x < p.width && y < p.height;
}
uint view_pixel(int u, int v)
{
    int x, y;
    float rx, ry;
    return view_point(u, v, x, y, rx, ry) ? screen_pixel(x, y) : 0u;
}
