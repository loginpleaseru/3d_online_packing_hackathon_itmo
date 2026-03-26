"""
Layer Compaction Operator

Slides items inside each layer to remove horizontal gaps.
Maintains feasibility constraints.

Works purely in layer representation.
"""

from typing import List


class LayerCompaction:

    def __init__(self, container):
        self.container = container

    def compact(self, chromosome):

        if not chromosome.layers:
            return chromosome

        for layer in chromosome.layers:

            if not layer.items:
                continue

            # Sort by y then x (row order)
            layer.items.sort(key=lambda it: (it.y, it.x))

            x_cursor = 0
            y_cursor = 0
            row_height = 0

            new_items = []

            for item in layer.items:

                w = item.w
                h = item.h

                # Move to next row if needed
                if x_cursor + w > self.container.width:

                    x_cursor = 0
                    y_cursor += row_height
                    row_height = 0

                # Check container boundary
                if y_cursor + h > self.container.height:
                    new_items.append(item)
                    continue

                # Slide item
                item.x = x_cursor
                item.y = y_cursor

                new_items.append(item)

                x_cursor += w
                row_height = max(row_height, h)

            layer.items = new_items

        return chromosome