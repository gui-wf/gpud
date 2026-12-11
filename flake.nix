{
  description = "gpud - a socket-activated local inference daemon on Vulkan";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    crane.url = "github:ipetkov/crane";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      crane,
      fenix,
      flake-utils,
      ...
    }:
    {
      homeManagerModules.default = import ./nix/hm-module.nix self;
      homeManagerModules.gpud = self.homeManagerModules.default;
    }
    // flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
        toolchain = fenix.packages.${system}.stable.toolchain;
        craneLib = (crane.mkLib pkgs).overrideToolchain toolchain;

        # Kernels (*.comp, *.glsl) are compiled by glslang at build time; the
        # fixtures (*.f32) and voice prompts (*.safetensors) are include_bytes!'d; tools (*.py) are
        # read by tests.
        src = pkgs.lib.cleanSourceWith {
          src = ./.;
          filter =
            path: type:
            (craneLib.filterCargoSources path type)
            || (builtins.match ".*\\.(toml|json|sha256|md|comp|glsl|f32|py|safetensors)$" path != null);
        };
        commonArgs = {
          inherit src;
          pname = "gpud";
          version = "0.1.0";
          strictDeps = true;
          nativeBuildInputs = [
            pkgs.makeWrapper
            pkgs.glslang
            pkgs.spirv-tools
          ];
        };
        cargoArtifacts = craneLib.buildDepsOnly commonArgs;

        gpud = craneLib.buildPackage (
          commonArgs
          // {
            inherit cargoArtifacts;
            cargoExtraArgs = "-p spirivia-infer --bin spirivia-gpud --bin spirivia-infer";
            doCheck = false;
            # libvulkan is loaded at run time.
            postFixup = ''
              for b in spirivia-gpud spirivia-infer; do
                wrapProgram $out/bin/$b --prefix LD_LIBRARY_PATH : ${pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ]}
              done
            '';
          }
        );

        # The client crate is a library: build and test it (no Vulkan needed).
        client = craneLib.buildPackage (
          commonArgs
          // {
            inherit cargoArtifacts;
            pname = "spirivia-infer-client";
            cargoExtraArgs = "-p spirivia-infer-client";
          }
        );
      in
      {
        packages = {
          inherit gpud client;
          default = gpud;
        };

        checks = {
          inherit gpud client;
          # The client only, warnings allowed: the engine still has deny-level
          # clippy findings.
          clippy-client = craneLib.cargoClippy (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoClippyExtraArgs = "-p spirivia-infer-client --all-targets";
            }
          );
          # Host-only tests. The engine's integration tests need a Vulkan device
          # and model fixtures (see infer/tests/common), which the sandbox lacks:
          # run those from `nix develop`.
          test-client = craneLib.cargoTest (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoTestExtraArgs = "-p spirivia-infer-client";
            }
          );
          test-infer-lib = craneLib.cargoTest (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoTestExtraArgs = "-p spirivia-infer --lib";
            }
          );
        };

        devShells.default = craneLib.devShell {
          inputsFrom = [ gpud ];
          packages = with pkgs; [
            rust-analyzer
            vulkan-loader
            vulkan-headers
            vulkan-tools
            vulkan-validation-layers
            glslang
            spirv-tools
          ];
          VK_LAYER_PATH = "${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
        };
      }
    );
}
