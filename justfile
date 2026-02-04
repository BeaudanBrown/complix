regen:
  COMPLIX_DEBUG=1 ./out/result/bin/complix build --max-tokens 10000

[working-directory: "out"]
build args='':
  nix develop . -c cargo build {{args}}

[working-directory: "out"]
nix-build:
  nix build
