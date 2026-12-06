# Train the SentencePiece unigram that model.yaml names (model.tokenizer, model.vocab_size) on every
# training source's transcripts. The base LibriSpeech manifest, not train_sp2: its speed-perturbed
# copies would count each line twice.
from src.shared_kernel.Config_Adapter import get_config
from src.slices.BuildManifest.TrainTokenizer_Command import TrainTokenizerCommand
from src.slices.BuildManifest.TrainTokenizer_Handler import train_tokenizer


def main() -> None:
    m = get_config().model
    model = train_tokenizer(
        TrainTokenizerCommand(
            manifests=("data/manifests/train.jsonl", "data/manifests/cv-train.jsonl"),
            model_prefix=m.tokenizer.removesuffix(".model"),
            vocab_size=m.vocab_size,
        )
    )
    print(f"tokenizer: {model}")


if __name__ == "__main__":
    main()
