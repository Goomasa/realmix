#include "renderer/renderer.h"

using Renderer = rmx::Renderer;

int main(int argc, char* argv[]) {
    std::string setting_file =
        argc <= 1 ? "settings/test-setting.json" : std::string(argv[1]);
    Renderer renderer = Renderer(setting_file);
}