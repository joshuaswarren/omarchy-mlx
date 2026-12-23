# SPDX-License-Identifier: MIT
"""Generation options and indexed suffix proposals for the patched mlx-lm CLI."""

from pathlib import Path

# Project Maya's NemoChonk policy. Use --quantized-kv-start on smaller devices.
AUTO_KV_START = 512 * 1024


class PromptCopy:
    """Index only committed tokens. Keep the last four continuations per suffix key."""

    def __init__(self, tokens, minimum=3, maximum=32):
        if not 1 <= minimum <= maximum:
            raise ValueError('Expected 1 <= minimum <= maximum for prompt copy')
        self.minimum = minimum
        self.maximum = maximum
        self.tokens = []
        self.ends = {}
        for token in tokens:
            self.append(token)

    def append(self, token):
        # Only index a suffix once we know the token that followed it.
        end = len(self.tokens)
        if end >= self.minimum:
            key = tuple(self.tokens[-self.minimum:])
            positions = self.ends.setdefault(key, [])
            if len(positions) == 4:
                positions.pop(0)
            positions.append(end)
        self.tokens.append(token)

    def propose(self, count):
        tokens = self.tokens
        if count <= 0 or len(tokens) <= self.minimum:
            return []
        best, length = 0, 0
        for end in reversed(self.ends.get(tuple(tokens[-self.minimum:]), ())):
            n = self.minimum
            while n < min(end, self.maximum) and tokens[end - n - 1] == tokens[-n - 1]:
                n += 1
            if n > length:
                best, length = end, n
        return tokens[best:best + count] if length else []


def add_options(parser):
    parser.add_argument('--kv', choices=('f16', 'q8', 'auto'),
                        help='Keep native KV, use Q8, or switch to Q8 at --quantized-kv-start (auto: 524288).')
    parser.add_argument('--prompt-copy', action='store_true',
                        help='Propose up to seven matching continuation tokens. Verify each with the target.')
    parser.add_argument('--draft-vocab', metavar='auto|FILE',
                        help='DFlash2 only: use the first 32768 ids or a Maya int32 shortlist file.')
    parser.add_argument('--draft-vocab-dynamic', type=int, default=4096, metavar='N',
                        help='Maximum number of additional conversation tokens in the shortlist.')
    parser.add_argument('--discover-drafter', action='store_true',
                        help='Print the compatible Hub drafter ID and exit without loading weights.')


def configure(parser, args, default_start):
    if args.kv and (args.kv_bits is not None or getattr(args, 'seal_kv', False)):
        parser.error('--kv conflicts with --kv-bits and --seal-kv')
    if args.kv in ('q8', 'auto'):
        args.kv_bits = 8
        if args.quantized_kv_start is None:
            args.quantized_kv_start = AUTO_KV_START if args.kv == 'auto' else 0
    if args.quantized_kv_start is None:
        args.quantized_kv_start = default_start
    if args.quantized_kv_start < 0 or args.draft_vocab_dynamic < 0:
        parser.error('KV start and dynamic vocabulary size must be nonnegative')
    if args.prompt_copy and (args.max_kv_size is not None or args.num_draft_tokens < 1):
        parser.error('--prompt-copy requires positive --num-draft-tokens and no --max-kv-size')


def resolve_draft(parser, args, target):
    """Resolve auto before the target loads. Never fetch weights for a suggestion."""
    from .omarchy_drafter import cached_drafter, discover_drafter

    if args.discover_drafter or args.draft_model == 'auto':
        repo = discover_drafter(str(target))
        if not repo:
            parser.error(f'No compatible drafter found for {target}')
        if args.discover_drafter:
            print(repo)
            parser.exit()
        try:
            args.draft_model = str(cached_drafter(repo))
        except FileNotFoundError as error:
            parser.error(str(error))
    if args.draft_model and Path(args.draft_model).is_dir():
        import json

        cfg = json.loads((Path(args.draft_model) / 'config.json').read_text())
        if 'DFlash2DraftModel' in cfg.get('architectures', []):
            if args.max_kv_size is not None:
                parser.error('DFlash2 does not accept --max-kv-size')
            return True
    if args.draft_vocab or (args.prompt_copy and args.draft_model):
        parser.error('Use --draft-model auto or a local DFlash2 snapshot for this drafting combination')
    return False
