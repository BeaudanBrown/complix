{
  description = "Complix Next - Rust CLI project";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        
        # Project metadata
        projectName = "complix";
        projectVersion = "0.1.0";

        # Build configuration
        # REMINDER: Run `cargo generate-lockfile` and commit Cargo.lock when Cargo.toml changes.
        # Cargo.lock must exist in the repository for the Nix build to succeed.
        complixPackage = pkgs.rustPlatform.buildRustPackage {
          pname = projectName;
          version = projectVersion;

          src = ./.;

          cargoLock = {
            lockFile = ./Cargo.lock;
          };

          # Add runtime dependencies here if needed
          buildInputs = [ ];

          # Add build-time dependencies here if needed
          nativeBuildInputs = [ ];

          meta = with pkgs.lib; {
            description = "Complix Next CLI tool";
            homepage = "https://github.com/youruser/complix-next";
            license = licenses.mit;
            maintainers = [ ];
          };
        };
      in
      {
        # Default package for `nix build`
        packages.default = complixPackage;
        packages.complix = complixPackage;

        # App definitions for `nix run`
        apps.complix = flake-utils.lib.mkApp {
          drv = complixPackage;
        };
        apps.default = self.apps.${system}.complix;

        # Development shell for `nix develop`
        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            rust-analyzer
          ];

          shellHook = ''
            echo "Complix Next Development Environment"
            echo "Rust version: $(rustc --version)"
          '';
        };
      }
    );
}