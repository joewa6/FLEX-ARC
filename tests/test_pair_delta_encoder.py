from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas


def test_pair_delta_encoder_extracts_shape_and_tile_hints() -> None:
    task = ArcTask(
        task_id="tile",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1]], output=[[1, 1], [1, 1]]),
            ArcPair(input=[[2]], output=[[2, 2], [2, 2]]),
        ],
        test_pairs=[ArcPair(input=[[3]], output=[[3, 3], [3, 3]])],
    )
    deltas = encode_task_deltas(task)
    assert len(deltas) == 2
    assert deltas[0].same_shape is False
    assert deltas[0].tile_hint == {"rows": 2, "cols": 2, "source": "whole"}

