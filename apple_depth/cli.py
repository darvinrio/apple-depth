"""CLI orchestration for depth conversion."""

from collections.abc import Sequence

from loguru import logger

from apple_depth.config import is_video, parse_and_validate
from apple_depth.model import load_model
from apple_depth.processing import peak_rss_gb, predict_image, predict_video


def main(argv: Sequence[str] | None = None) -> int:
    """Run the depth-conversion CLI.

    Args:
        argv: Arguments to parse, or None for sys.argv.

    Returns:
        Process exit code: 0 on success, 1 on runtime failure.

    Raises:
        SystemExit: Exit code 2 with usage on stderr if input is invalid.
    """
    config = parse_and_validate(argv)

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        bundle = load_model(config.preset, config.precision, config.device)
        if is_video(config.input_path):
            predict_video(config, bundle)
        else:
            predict_image(config, bundle)
    except (OSError, RuntimeError, ValueError) as error:
        logger.exception(f"Failed: {error}")
        return 1
    logger.info(f"Peak memory: {peak_rss_gb():.2f} GB RSS.")
    return 0
