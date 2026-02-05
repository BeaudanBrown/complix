{
  description = "Complix: A build system and compiler for LLM-assisted software development";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        
        complixPackage = pkgs.rustPlatform.buildRustPackage {
          pname = "complix";
          version = "0.1.0";
          src = ./.;

          cargoLock = {
            lockFile = ./Cargo.lock;
          };

          nativeBuildInputs = [
            pkgs.pkg-config
          ];

          buildInputs = [
            pkgs.openssl
          ];

          doCheck = true;
        };
      in
      {
        packages.complix = complixPackage;
        packages.default = complixPackage;

        apps.complix = flake-utils.lib.mkApp {
          drv = complixPackage;
        };
        apps.default = self.apps.${system}.complix;

        devShells.default = pkgs.mkShell {
          buildInputs = [
            pkgs.rustc
            pkgs.cargo
            pkgs.rust-analyzer
            pkgs.clippy
            pkgs.rustfmt
            pkgs.pkg-config
            pkgs.openssl
          ];

          shellHook = ''
            export RUST_LOG=info
          '';
        };
      }
    );
}