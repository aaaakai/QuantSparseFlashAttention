"""Exercise writes across batch slices with shared physical pages on graph replay."""
import verify_model_grid as grid


def remapped(generator):
    def inputs(batch, span, capacity):
        tensors, offsets = generator(batch, span, capacity)
        q, kv, indices, table, lengths = tensors
        # Point each sequence into the previous sequence's pool. Share a page across all rows.
        table.copy_(table.roll(1, dims=0))
        table[:, 1:2].copy_(table[0, :1].clone().expand(batch, 1))
        # Cover negative descriptors and validity changes for a subset of query rows.
        indices[span - 1::span, -16:].fill_(-1)
        lengths[::2].sub_(37)
        return tensors, offsets
    return inputs


if __name__ == '__main__':
    grid.inputs = remapped(grid.inputs)
    grid.main()