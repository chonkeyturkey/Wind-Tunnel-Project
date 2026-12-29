#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <vector>
#include <algorithm>
#include <cmath>

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------
static const float kRefSpeed   = 40.0f;   // wind speed (m/s) that maps to full "red"
static const float kAirDensity = 100.0f;  // kg/m^3
static const float kFitSize    = 4.0f;    // loaded models are normalised to this largest dimension
static const Vector3 kWindDir  = { 1.0f, 0.0f, 0.0f }; // wind blows toward +X

struct WindParticle {
    Vector3 position;
};

// Maps 0.0 to 1.0 pressure value to a softer, less saturated heatmap color
Color PressureToColor(float pressure) {
    pressure = Clamp(pressure, 0.0f, 1.0f);
    float hue = (1.0f - pressure) * 240.0f; // Blue (Low) -> Green -> Red (High)
    return ColorFromHSV(hue, 0.55f, 0.85f);
}

// Sphere mesh with a vertex-color buffer allocated up front.
// FIX: triangle winding was clockwise when seen from outside, so back-face
// culling hid the near side and the sphere looked inside-out.
Mesh GenerateColoredSphere(float radius, int rings, int slices) {
    Mesh mesh = { 0 };
    mesh.vertexCount   = (rings + 1) * (slices + 1);
    mesh.triangleCount = rings * slices * 2;

    mesh.vertices = (float*)RL_MALLOC(mesh.vertexCount * 3 * sizeof(float));
    mesh.normals  = (float*)RL_MALLOC(mesh.vertexCount * 3 * sizeof(float));
    mesh.colors   = (unsigned char*)RL_MALLOC(mesh.vertexCount * 4 * sizeof(unsigned char));
    mesh.indices  = (unsigned short*)RL_MALLOC(mesh.triangleCount * 3 * sizeof(unsigned short));

    int vIndex = 0;
    for (int r = 0; r <= rings; r++) {
        float phi = ((float)r / rings) * PI;
        for (int s = 0; s <= slices; s++) {
            float theta = ((float)s / slices) * 2.0f * PI;

            float x = cosf(theta) * sinf(phi);
            float y = cosf(phi);
            float z = sinf(theta) * sinf(phi);

            mesh.vertices[vIndex * 3 + 0] = x * radius;
            mesh.vertices[vIndex * 3 + 1] = y * radius;
            mesh.vertices[vIndex * 3 + 2] = z * radius;

            mesh.normals[vIndex * 3 + 0] = x;
            mesh.normals[vIndex * 3 + 1] = y;
            mesh.normals[vIndex * 3 + 2] = z;

            mesh.colors[vIndex * 4 + 0] = 255;
            mesh.colors[vIndex * 4 + 1] = 255;
            mesh.colors[vIndex * 4 + 2] = 255;
            mesh.colors[vIndex * 4 + 3] = 255;
            vIndex++;
        }
    }

    int iIndex = 0;
    for (int r = 0; r < rings; r++) {
        for (int s = 0; s < slices; s++) {
            int current = r * (slices + 1) + s;
            int next    = current + slices + 1;

            // Counter-clockwise when viewed from outside
            mesh.indices[iIndex++] = current;
            mesh.indices[iIndex++] = current + 1;
            mesh.indices[iIndex++] = next;

            mesh.indices[iIndex++] = current + 1;
            mesh.indices[iIndex++] = next + 1;
            mesh.indices[iIndex++] = next;
        }
    }

    UploadMesh(&mesh, true); // dynamic: we rewrite the color buffer
    return mesh;
}

// FIX: UploadMesh() silently does nothing if the mesh already has a VAO, so the
// old code never created a color buffer for loaded OBJ models and
// UpdateMeshBuffer() then wrote into a buffer that did not exist.
// Release the GPU buffers first, then upload again with a color attribute.
static void PrepareMeshForColors(Mesh& mesh) {
    if (mesh.colors == NULL) {
        mesh.colors = (unsigned char*)RL_MALLOC(mesh.vertexCount * 4 * sizeof(unsigned char));
        for (int i = 0; i < mesh.vertexCount * 4; i++) mesh.colors[i] = 255;
    }
    if (mesh.vaoId > 0) {
        if (mesh.vboId != NULL) {
            for (int i = 0; i < 7; i++) {      // pos, uv, normal, color, tangent, uv2, indices
                if (mesh.vboId[i] != 0) rlUnloadVertexBuffer(mesh.vboId[i]);
            }
            RL_FREE(mesh.vboId);
            mesh.vboId = NULL;
        }
        rlUnloadVertexArray(mesh.vaoId);
        mesh.vaoId = 0;
    }
    UploadMesh(&mesh, true);
}

// Recolors vertices by how directly they face the wind, scaled by dynamic pressure (v^2).
// 'orientation' is the pure rotation applied to the model (no translation/scale).
void UpdateMeshPressureColors(Model& model, Vector3 windDir, float windSpeed, Matrix orientation) {
    Vector3 intakeDir = Vector3Negate(Vector3Normalize(windDir));
    float dynamicPressureScale = (windSpeed * windSpeed) / (kRefSpeed * kRefSpeed);

    for (int m = 0; m < model.meshCount; m++) {
        Mesh& mesh = model.meshes[m];
        if (mesh.colors == NULL || mesh.normals == NULL) continue;

        for (int i = 0; i < mesh.vertexCount; i++) {
            Vector3 localNormal = { mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2] };
            Vector3 worldNormal = Vector3Transform(localNormal, orientation);

            float rawPressure = std::max(0.0f, Vector3DotProduct(worldNormal, intakeDir));
            Color col = PressureToColor(rawPressure * dynamicPressureScale);

            mesh.colors[i * 4 + 0] = col.r;
            mesh.colors[i * 4 + 1] = col.g;
            mesh.colors[i * 4 + 2] = col.b;
            mesh.colors[i * 4 + 3] = col.a;
        }

        UpdateMeshBuffer(mesh, 3, mesh.colors, mesh.vertexCount * 4 * (int)sizeof(unsigned char), 0);
    }
}

// Potential (inviscid) flow around a sphere of radius 'a' at 'center'.
// Returns velocity in the same units as U. Gives smooth deflection around the
// body and a proper stagnation point, unlike a simple radial push.
static Vector3 SphereFlowVelocity(Vector3 pos, Vector3 center, float a, Vector3 d, float U) {
    Vector3 r = Vector3Subtract(pos, center);
    float rr = Vector3Length(r);
    if (rr < 1e-4f) return Vector3Scale(d, U);

    Vector3 rhat = Vector3Scale(r, 1.0f / rr);
    if (rr <= a) return Vector3Scale(rhat, U); // inside: shove outward

    float k  = (a * a * a) / (rr * rr * rr);
    float dr = Vector3DotProduct(d, rhat);
    Vector3 v = Vector3Subtract(Vector3Scale(d, 1.0f + 0.5f * k),
                                Vector3Scale(rhat, 1.5f * k * dr));
    return Vector3Scale(v, U);
}

static void RespawnParticle(WindParticle& p, Vector3 center, float a) {
    for (int attempt = 0; attempt < 8; attempt++) {
        p.position = Vector3{ -8.0f,
                              (float)GetRandomValue(-45, 45) / 10.0f,
                              (float)GetRandomValue(-45, 45) / 10.0f };
        if (Vector3Distance(p.position, center) > a * 1.05f) return;
    }
}

int main() {
    const int screenWidth  = 1280;
    const int screenHeight = 720;
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(screenWidth, screenHeight, "Interactive CAD Aerodynamic Pressure Visualizer");

    Camera3D camera = { 0 };
    camera.position   = Vector3{ 0.0f, 0.0f, 10.0f };
    camera.target     = Vector3{ 0.0f, 0.0f, 0.0f };
    camera.up         = Vector3{ 0.0f, 1.0f, 0.0f };
    camera.fovy       = 45.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    // --- Model -------------------------------------------------------------
    Model model;
    float baseScale = 1.0f;                 // auto-fit scale for loaded models
    Vector3 localCenter = { 0.0f, 0.0f, 0.0f };

    if (FileExists("assets/custom_shape.obj")) {
        model = LoadModel("assets/custom_shape.obj");
        for (int i = 0; i < model.meshCount; i++) PrepareMeshForColors(model.meshes[i]);

        // Normalise size and pivot so any CAD export fits the tunnel and spins about its center
        BoundingBox bb = GetModelBoundingBox(model);
        Vector3 size = Vector3Subtract(bb.max, bb.min);
        float maxDim = std::max(size.x, std::max(size.y, size.z));
        if (maxDim > 1e-6f) baseScale = kFitSize / maxDim;
        localCenter = Vector3Scale(Vector3Add(bb.min, bb.max), 0.5f);
    } else {
        Mesh sphereMesh = GenerateColoredSphere(2.0f, 32, 32);
        model = LoadModelFromMesh(sphereMesh);
    }

    Vector3 modelPosition = { 0.0f, 0.0f, 0.0f };
    Matrix  orientation   = MatrixIdentity();   // accumulated rotation (no Euler gimbal lock)
    float   modelScale    = 1.0f;
    float   windSpeed     = 25.0f;
    bool    showWires     = true;
    bool    colorsDirty   = true;

    // --- Particles ---------------------------------------------------------
    const int particleCount = 400;
    std::vector<WindParticle> particles(particleCount);
    for (auto& p : particles) {
        p.position = Vector3{ (float)GetRandomValue(-80, 70) / 10.0f,
                              (float)GetRandomValue(-45, 45) / 10.0f,
                              (float)GetRandomValue(-45, 45) / 10.0f };
    }

    Vector2 previousMousePos = GetMousePosition();
    SetTargetFPS(60);

    while (!WindowShouldClose()) {
        float dt = std::min(GetFrameTime(), 0.05f); // avoid huge steps after a stall
        Vector2 currentMousePos = GetMousePosition();
        Vector2 mouseDelta = Vector2Subtract(currentMousePos, previousMousePos);
        previousMousePos = currentMousePos;

        // 1. Controls ------------------------------------------------------
        float oldSpeed = windSpeed;
        if (IsKeyDown(KEY_UP))   windSpeed += 10.0f * dt;
        if (IsKeyDown(KEY_DOWN)) windSpeed = std::max(1.0f, windSpeed - 10.0f * dt);
        if (windSpeed != oldSpeed) colorsDirty = true;

        if (IsKeyDown(KEY_Q)) modelScale = std::max(0.2f, modelScale - 1.5f * dt);
        if (IsKeyDown(KEY_E)) modelScale = std::min(4.0f, modelScale + 1.5f * dt);

        if (IsKeyPressed(KEY_W)) showWires = !showWires;
        if (IsKeyPressed(KEY_R)) {
            orientation   = MatrixIdentity();
            modelPosition = Vector3{ 0.0f, 0.0f, 0.0f };
            modelScale    = 1.0f;
            colorsDirty   = true;
        }

        // Zoom (wheel or +/-), clamped so the camera can't pass through the target
        float wheel = GetMouseWheelMove();
        if (IsKeyDown(KEY_EQUAL) || IsKeyDown(KEY_KP_ADD))      wheel += 5.0f * dt;
        if (IsKeyDown(KEY_MINUS) || IsKeyDown(KEY_KP_SUBTRACT)) wheel -= 5.0f * dt;

        Vector3 viewDir = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
        float camDist   = Vector3Distance(camera.position, camera.target);
        if (wheel != 0.0f) {
            camDist = Clamp(camDist - wheel * 0.8f, 3.0f, 40.0f);
            camera.position = Vector3Subtract(camera.target, Vector3Scale(viewDir, camDist));
        }

        // Drag: rotate, or pan with Shift/Ctrl
        bool isDragging = IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
        bool isPanModifier = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT) ||
                             IsKeyDown(KEY_LEFT_CONTROL) || IsKeyDown(KEY_RIGHT_CONTROL);

        if (isDragging && (mouseDelta.x != 0.0f || mouseDelta.y != 0.0f)) {
            if (isPanModifier) {
                float panScale = 0.0015f * camDist; // consistent feel at any zoom
                modelPosition.x += mouseDelta.x * panScale;
                modelPosition.y -= mouseDelta.y * panScale;
            } else {
                // Screen-space trackball: rotate about world Y (horizontal drag) and X (vertical drag)
                Matrix delta = MatrixMultiply(MatrixRotateY(mouseDelta.x * 0.01f),
                                              MatrixRotateX(mouseDelta.y * 0.01f));
                orientation = MatrixMultiply(orientation, delta);
                colorsDirty = true;
            }
        }

        // 2. Wind particles: potential flow around the body ----------------
        float worldSpeed = windSpeed * 0.6f;                       // world units / second
        float obstacleR  = 0.5f * kFitSize * modelScale;           // bounding-sphere approximation
        for (auto& p : particles) {
            Vector3 v = SphereFlowVelocity(p.position, modelPosition, obstacleR, kWindDir, worldSpeed);
            p.position = Vector3Add(p.position, Vector3Scale(v, dt));

            // Keep Euler integration from tunnelling into the body
            Vector3 rel = Vector3Subtract(p.position, modelPosition);
            float dist = Vector3Length(rel);
            if (dist < obstacleR * 1.02f && dist > 1e-4f) {
                p.position = Vector3Add(modelPosition, Vector3Scale(rel, obstacleR * 1.02f / dist));
            }

            if (p.position.x > 8.0f || p.position.x < -9.0f ||
                std::fabs(p.position.y) > 6.0f || std::fabs(p.position.z) > 6.0f) {
                RespawnParticle(p, modelPosition, obstacleR);
            }
        }

        // 3. Heatmap colors (only when something that affects them changed) -
        if (colorsDirty) {
            UpdateMeshPressureColors(model, kWindDir, windSpeed, orientation);
            colorsDirty = false;
        }

        // FIX: the old code only changed vertex colors with modelRotation but never
        // actually rotated the drawn model. Apply rotation (about the model's own center) here.
        model.transform = MatrixMultiply(
            MatrixTranslate(-localCenter.x, -localCenter.y, -localCenter.z), orientation);
        float drawScale = baseScale * modelScale;

        // 4. Rendering -----------------------------------------------------
        BeginDrawing();
            ClearBackground(Color{ 15, 17, 23, 255 });

            BeginMode3D(camera);
                DrawModel(model, modelPosition, drawScale, WHITE);
                if (showWires) DrawModelWires(model, modelPosition, drawScale, Color{ 0, 0, 0, 120 });

                for (const auto& p : particles) {
                    DrawSphereEx(p.position, 0.035f, 4, 4, Fade(SKYBLUE, 0.7f));
                }

                // Wind direction arrow
                DrawLine3D(Vector3{ -6.0f, 0.0f, 0.0f }, Vector3{ -3.0f, 0.0f, 0.0f }, RED);
                DrawCylinderEx(Vector3{ -3.0f, 0.0f, 0.0f }, Vector3{ -2.6f, 0.0f, 0.0f }, 0.2f, 0.0f, 16, RED);
            EndMode3D();

            // HUD
            float q = 0.5f * kAirDensity * windSpeed * windSpeed;
            DrawRectangle(10, 10, 410, 200, Fade(BLACK, 0.75f));
            DrawText(TextFormat("Wind Speed: %.1f m/s (UP/DOWN)", windSpeed), 20, 20, 15, GREEN);
            DrawText(TextFormat("Dynamic pressure: %.0f Pa", q), 20, 40, 14, GREEN);
            DrawText(TextFormat("Object Scale: %.2f (Q / E)", modelScale), 20, 62, 15, YELLOW);
            DrawText("Click + Drag: Rotate Model", 20, 88, 13, RAYWHITE);
            DrawText("Shift/Ctrl + Drag: Pan Model", 20, 106, 13, RAYWHITE);
            DrawText("Scroll or +/- Keys: Zoom", 20, 124, 13, RAYWHITE);
            DrawText("W: Toggle Wireframe   R: Reset", 20, 142, 13, RAYWHITE);

            DrawText("Low", 20, 170, 12, SKYBLUE);
            for (int i = 0; i < 100; i++) {
                DrawRectangle(60 + i, 168, 1, 14, PressureToColor(i / 99.0f));
            }
            DrawText(TextFormat("High (%.0f m/s = full scale)", kRefSpeed), 168, 170, 12, Color{ 255, 120, 120, 255 });

            DrawFPS(GetScreenWidth() - 90, 10);
        EndDrawing();
    }

    UnloadModel(model);
    CloseWindow();
    return 0;
}
