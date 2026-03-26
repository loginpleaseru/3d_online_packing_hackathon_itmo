import logging
import random
from typing import List

from ga.chromosome import Chromosome, Layer, LayerItem
from core.items import Item
from core.container import Container
from core.geometry import get_rotations
from config import GENPACKConfig

logger = logging.getLogger(__name__)

class Population:
    def __init__(
        self,
        size: int,
        residual_items: List[Item],
        container: Container,
        config: GENPACKConfig,
    ):
        self.size = size
        self.residual_items = residual_items
        self.container = container
        self.config = config
        self.rng = random.Random(config.seed)
        self.individuals: List[Chromosome] = []

    def initialize(self):
        """
        Create `size` random layer-encoded chromosomes from the residual items.
        Groups items into valid 2D layers greedily.
        """
        self.individuals = []
        for _ in range(self.size):
            shuffled = list(self.residual_items)
            self.rng.shuffle(shuffled)
            
            chrom = self._pack_items_into_layers(shuffled)
            self.individuals.append(chrom)

        logger.info(f"Population initialised: {len(self.individuals)} chromosomes")

    def _pack_items_into_layers(self, items: List[Item]) -> Chromosome:
        """
        Greedy 2D bin-packing to form layered shelves from a sequence of items.
        """
        layers: List[Layer] = []
        unpacked_items: List[Item] = []
        
        current_layer = Layer()
        shelf_y = 0.0
        shelf_depth = 0.0
        x_cursor = 0.0
        layer_max_w = self.container.width
        layer_max_h = self.container.height

        for item in items:
            rotations = get_rotations(item.width, item.height, item.depth, item.allowed_rotations)
            self.rng.shuffle(rotations) # Randomize initial orientation
            placed = False
            
            for rot, w, h, d in rotations:
                # 1. Try current shelf
                if x_cursor + w <= layer_max_w + 1e-9 and shelf_y + h <= layer_max_h + 1e-9:
                    current_layer.items.append(LayerItem(item.id, x_cursor, shelf_y, rot, w, h, d, item.weight))
                    current_layer.max_d = max(current_layer.max_d, d)
                    x_cursor += w
                    shelf_depth = max(shelf_depth, h)
                    placed = True
                    break

                # 2. Try new shelf on same layer
                elif shelf_y + shelf_depth + h <= layer_max_h + 1e-9 and w <= layer_max_w + 1e-9:
                    shelf_y += shelf_depth
                    shelf_depth = h
                    x_cursor = w
                    current_layer.items.append(LayerItem(item.id, 0.0, shelf_y, rot, w, h, d, item.weight))
                    current_layer.max_d = max(current_layer.max_d, d)
                    placed = True
                    break

            if not placed:
                # Close layer, start new one
                if current_layer.items:
                    layers.append(current_layer)
                
                # Try placing item in the new layer
                current_layer = Layer()
                shelf_y = 0.0
                shelf_depth = 0.0
                x_cursor = 0.0
                
                # Check if fits empty layer (using the same shuffled rotations)
                for rot, w, h, d in rotations:
                    if w <= layer_max_w + 1e-9 and h <= layer_max_h + 1e-9:
                        current_layer.items.append(LayerItem(item.id, 0.0, 0.0, rot, w, h, d, item.weight))
                        current_layer.max_d = max(current_layer.max_d, d)
                        x_cursor = w
                        shelf_depth = h
                        placed = True
                        break
                        
                if not placed:
                    unpacked_items.append(item)

        if current_layer.items:
            layers.append(current_layer)

        return Chromosome(layers=layers, unpacked_items=unpacked_items)

    def sort_by_fitness(self):
        self.individuals.sort(reverse=True)

    def get_best(self) -> Chromosome:
        return self.individuals[0]

    def get_mean_fitness(self) -> float:
        if not self.individuals:
            return 0.0
        return sum(c.fitness for c in self.individuals) / len(self.individuals)

    def replace_worst(self, children: List[Chromosome]):
        self.individuals[-len(children):] = children
        self.sort_by_fitness()