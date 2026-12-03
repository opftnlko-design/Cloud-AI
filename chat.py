"""Run an interactive chat with a locally trained Cloud checkpoint."""

import argparse

import torch

from cloud_ai import BOS_ID, CloudModel, encode, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with Cloud locally; no remote AI service is used.")
    parser.add_argument("--model", default="checkpoints/cloud.pt", help="path to a checkpoint produced by train.py")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")

    model: CloudModel = load_checkpoint(args.model, args.device)
    print("Cloud is ready. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if user_text.lower() in {"exit", "quit"}:
            break
        prompt = f"User: {user_text}\nCloud:"
        tokens = torch.tensor([[BOS_ID, *encode(prompt)]], dtype=torch.long, device=args.device)
        result = model.generate(
            tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        answer = result[0, tokens.shape[1] :].tolist()
        print(f"Cloud: {__import__('cloud_ai').decode(answer).strip()}")


if __name__ == "__main__":
    main()
