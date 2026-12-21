export type Point3 = { x: number; y: number; z: number };
export type MeasurementMode = "distance" | "polyline" | "area";
export function measurePoints(points: Point3[]) {
  if (points.length < 2)
    return { directMm: null, polylineMm: null, areaMm2: null };
  const distance = (a: Point3, b: Point3) =>
    Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const directMm = distance(points[0], points[points.length - 1]);
  let polylineMm = 0;
  for (let i = 1; i < points.length; i++)
    polylineMm += distance(points[i - 1], points[i]);
  let areaMm2: number | null = null;
  if (points.length >= 3) {
    let x = 0,
      y = 0,
      z = 0;
    for (let i = 0; i < points.length; i++) {
      const a = points[i],
        b = points[(i + 1) % points.length];
      x += a.y * b.z - a.z * b.y;
      y += a.z * b.x - a.x * b.z;
      z += a.x * b.y - a.y * b.x;
    }
    areaMm2 = Math.hypot(x, y, z) / 2;
  }
  return { directMm, polylineMm, areaMm2 };
}
