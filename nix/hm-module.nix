# gpud as its own user service: a socket that starts the worker on the first connection, and the
# worker, which unloads idle models and exits when nobody uses it. Any local tool (Spirivia,
# hypodj, clfl) talks to the socket; none of them has to enable anything else for it to exist.
self:
{ config, lib, pkgs, ... }:
let
  cfg = config.services.gpud;
  src = default: description: lib.mkOption { type = lib.types.nullOr lib.types.str; inherit default description; };
  gpudConfig = pkgs.writeText "gpud.json" (builtins.toJSON ({
    socket = cfg.socket;
    blob_dir = "${cfg.stateDir}/blobs";
    cache_dir = "${cfg.stateDir}/pipelines";
    probe_dir = "${cfg.stateDir}/probe";
    idle_s = cfg.idleSeconds;
    exit_s = cfg.exitSeconds;
    reserve_mb = cfg.reserveMb;
    diarize_slots = cfg.diarizeSlots;
    models = lib.filterAttrs (_: v: v != null) cfg.models;
  } // cfg.extraConfig));
in
{
  options.services.gpud = {
    enable = lib.mkEnableOption "gpud, the local inference worker on Vulkan (socket-activated)";
    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.gpud;
      defaultText = lib.literalExpression "gpud.packages.\${system}.gpud";
      description = "The package providing `bin/spirivia-gpud`.";
    };
    socket = lib.mkOption {
      type = lib.types.str;
      default = "%t/spirivia/gpu.sock";
      description = "The listening socket (systemd specifiers allowed). Clients default to this path (`spirivia_infer_client::default_socket`).";
    };
    stateDir = lib.mkOption { type = lib.types.str; default = "%S/spirivia/gpud"; description = "Packed model blobs, the pipeline-binary cache and behaviour-battery records."; };
    idleSeconds = lib.mkOption { type = lib.types.ints.unsigned; default = 300; description = "A model unused this long is unloaded."; };
    exitSeconds = lib.mkOption { type = lib.types.ints.unsigned; default = 600; description = "Exit after this long with nothing loaded and no client (the socket starts it again)."; };
    reserveMb = lib.mkOption { type = lib.types.ints.unsigned; default = 1024; description = "RAM left free beyond what the worker takes (loads are sized from MemAvailable minus this)."; };
    diarizeSlots = lib.mkOption { type = lib.types.ints.positive; default = 1; description = "Recordings diarized side by side."; };
    cores = lib.mkOption { type = lib.types.nullOr (lib.types.listOf lib.types.ints.unsigned); default = null; example = [ 0 2 4 6 ]; description = "CPUAffinity for the worker; null leaves placement to the kernel."; };
    slice = lib.mkOption {
      type = lib.types.str;
      default = "gpud.slice";
      description = ''
        The worker's slice. The default, `gpud.slice`, is gpud's own at the normal CPU weight: a
        dictation must not wait behind other background work for the CPU (systemd's
        `background.slice` has weight 30). Batch work yields inside gpud, at every unit boundary,
        not through the scheduler. Not app.slice or session.slice: the memory gate reads pressure
        there as the human's, and the worker must not count its own.
      '';
    };
    extraConfig = lib.mkOption { type = lib.types.attrsOf lib.types.anything; default = { }; description = "Further keys of the worker's JSON config (`ServeConfig::from_json`), merged last."; };
    models = lib.mkOption {
      description = ''
        Each model's source checkpoint. The worker packs a model into `''${stateDir}/blobs` on its
        first request (content-addressed, verified on every load). `hf:<owner>/<name>@<rev>[:<file>]`
        names a file of a Hugging Face cache snapshot (HF_HUB_CACHE, HF_HOME, else
        ~/.cache/huggingface/hub). A model left null answers `unavailable`.
      '';
      default = { };
      type = lib.types.submodule {
        freeformType = lib.types.attrsOf (lib.types.nullOr lib.types.str);
        options = {
          whisper_dir = src "hf:openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9" "Whisper large-v3-turbo HF snapshot dir.";
          w2v_checkpoint = src "hf:jonatasgrosman/wav2vec2-large-xlsr-53-portuguese@66153c537449086b14c100226b65a7cfa32b9bd0:model.safetensors" "wav2vec2 pt (align) model.safetensors.";
          w2v_vocab = src "hf:jonatasgrosman/wav2vec2-large-xlsr-53-portuguese@634ac655299bcdc46c83bc01da9bab52d2987e4f:vocab.json" "wav2vec2 pt vocab.json (the align dictionary).";
          w2v_en_checkpoint = src "${pkgs.fetchurl {
            url = "https://download.pytorch.org/torchaudio/models/wav2vec2_fairseq_base_ls960_asr_ls960.pth";
            hash = "sha256-SI/U8W3oRDj/yUUzQnjBufubcVmoBsEICxYRGpWMlF0=";
          }}" "wav2vec2 en (align) checkpoint: torchaudio's wav2vec2_fairseq_base_ls960_asr_ls960.pth.";
          nemotron_checkpoint = src "hf:nvidia/Nemotron-3-Diarization@52a432672732425e4c19765b9fec9b5810e6f4ba:model.safetensors" "Nemotron-3-Diarization model.safetensors.";
          granite_lm_dir = src "hf:ibm-granite/granite-4.2-3b@4e9c275e232f10211ec88644d106a1f6a1b60e06" "granite-4.2-3b HF snapshot dir, for `generate`.";
          qwen_lm_dir = src "hf:Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554" "Qwen3-4B-Instruct-2507 HF snapshot dir, for `generate` as qwen3-4b-instruct-2507.";
          qwen35_lm_dir = src "hf:Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a" "Qwen3.5-4B HF snapshot dir, for `generate` as qwen3.5-4b.";
          resnet_onnx = src null "WeSpeaker resnet293-LM ONNX, for `embed_speakers`.";
          granite_dir = src null "granite-embedding-107m model dir (model.onnx, tokenizer.json), for `embed_text`.";
          vad_checkpoint = src null "whisperx's VAD (pyannote segmentation pytorch_model.bin), for `vad`.";
        };
      };
    };
  };

  config = lib.mkIf cfg.enable {
    systemd.user.sockets.spirivia-gpud = {
      Unit.Description = "gpud socket (local inference on Vulkan)";
      Socket = { ListenStream = cfg.socket; SocketMode = "0600"; DirectoryMode = "0700"; };
      Install.WantedBy = [ "sockets.target" ];
    };
    # Normal CPU and I/O weight: placement no longer makes the worker idle, so interactive requests
    # keep their latency when the desktop or a build loads every core. Batch work gives way inside
    # gpud (interactive first at each unit boundary, batch deferred under memory pressure).
    systemd.user.slices.gpud = lib.mkIf (cfg.slice == "gpud.slice") { Unit.Description = "gpud, local inference"; };
    systemd.user.services.spirivia-gpud = {
      Unit = { Description = "gpud (local inference on Vulkan)"; Requires = [ "spirivia-gpud.socket" ]; };
      Service = {
        ExecStart = "${cfg.package}/bin/spirivia-gpud --config ${gpudConfig}";
        Slice = cfg.slice;
        StateDirectory = lib.removePrefix "%S/" cfg.stateDir;
        # 75: device lost; restart. A machine with no usable device keeps the worker up answering
        # `unavailable` and it exits 0, so it never loops; 3 is the older refusal exit, never restarted.
        Restart = "on-failure";
        RestartSec = 2;
        RestartPreventExitStatus = 3;
      } // lib.optionalAttrs (cfg.cores != null) { CPUAffinity = lib.concatMapStringsSep " " toString cfg.cores; };
    };
  };
}
