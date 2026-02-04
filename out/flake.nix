{
  description = "Complix Next Rust CLI project";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        projectName = "complix";
        projectVersion = "0.1.0";

        complixPackage = pkgs.rustPlatform.buildRustPackage {
          pname = projectName;
          version = projectVersion;
          src = ./.;
          cargoLock = {
            lockFile = ./Cargo.lock;
          };
          buildInputs = [ ];
          nativeBuildInputs = [ ];
        };
      in
      {
        packages.default = complixPackage;
        packages.complix = complixPackage;

        apps.complix = {
          type = "app";
          program = "${complixPackage}/bin/${projectName}";
        };
        apps.default = self.apps.${system}.complix;

        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            rust-analyzer
          ];
        };
      }
    );
}