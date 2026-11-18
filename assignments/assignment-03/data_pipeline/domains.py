"""Domain definitions. Everything domain-specific lives here; every pipeline stage is shared.

Each domain lists:
  definition   - the written scope (goes into the report; the CLIP filter enforces it)
  sources      - per-source search terms / label names and quotas
  clip         - zero-shot prompts: `positive` = in scope, `negative` = reasons to reject
  caption      - how the captioner should talk about the images
"""

LANDSCAPE_WIKI_QUERIES = [
    "mountain lake", "snowy mountains", "mountain valley", "alpine meadow", "waterfall",
    "river valley", "canyon", "desert sand dunes", "rocky desert", "beach sunset",
    "sea cliffs coast", "rocky coastline", "tropical beach", "fjord", "glacier",
    "volcano landscape", "autumn forest", "misty forest", "pine forest lake", "rolling hills",
    "green hills countryside", "wheat field landscape", "savanna landscape", "tundra landscape",
    "badlands", "lake reflection mountains", "sunrise over mountains", "sunset over lake",
    "milky way over mountains", "aurora borealis landscape", "winter landscape snow",
    "foggy valley", "salt flat", "mountain ridge clouds", "karst landscape", "lagoon",
    "wetland marsh landscape", "highlands landscape", "river gorge", "aerial view river forest",
]

FLOWER_WIKI_QUERIES = [
    "flower close-up", "red rose flower", "pink roses", "tulip flower", "tulip field",
    "sunflower", "sunflower field", "daisy flower", "lotus flower", "water lily pond",
    "orchid flower", "cherry blossom", "lavender flowers", "poppy flower", "poppy field",
    "wildflower meadow", "bouquet of flowers", "flowers in a vase", "flower garden",
    "hibiscus flower", "marigold flowers", "jasmine flowers", "lily flower", "peony flower",
    "dahlia flower", "hydrangea flowers", "magnolia blossom", "dandelion flower",
    "bluebells woodland", "cosmos flowers", "chrysanthemum flower", "iris flower",
    "morning glory flower", "frangipani flower", "bougainvillea flowers", "potted flowers",
    "dew drops on flower", "white flowers", "yellow flowers", "purple flowers",
]

# (scientific name on iNaturalist, plain name the captioner may use)
FLOWER_INAT_TAXA = [
    ("Rosa", "rose"), ("Tulipa", "tulip"), ("Helianthus", "sunflower"), ("Leucanthemum", "daisy"),
    ("Bellis perennis", "daisy"), ("Nelumbo", "lotus"), ("Nymphaea", "water lily"), ("Lilium", "lily"),
    ("Hibiscus", "hibiscus"), ("Tagetes", "marigold"), ("Iris", "iris"), ("Paeonia", "peony"),
    ("Dahlia", "dahlia"), ("Chrysanthemum", "chrysanthemum"), ("Orchidaceae", "orchid"),
    ("Lavandula", "lavender"), ("Papaver", "poppy"), ("Camellia", "camellia"), ("Magnolia", "magnolia"),
    ("Hydrangea", "hydrangea"), ("Gerbera", "gerbera daisy"), ("Narcissus", "daffodil"),
    ("Hyacinthus", "hyacinth"), ("Plumeria", "frangipani"), ("Bougainvillea", "bougainvillea"),
    ("Jasminum", "jasmine"), ("Calendula", "calendula"), ("Zinnia", "zinnia"), ("Petunia", "petunia"),
    ("Cosmos", "cosmos"), ("Anemone", "anemone"), ("Crocus", "crocus"), ("Gladiolus", "gladiolus"),
    ("Rhododendron", "rhododendron"), ("Prunus", "blossom"), ("Lupinus", "lupine"),
    ("Digitalis", "foxglove"), ("Centaurea", "cornflower"), ("Taraxacum", "dandelion"),
    ("Viola", "violet"), ("Campanula", "bellflower"), ("Pelargonium", "geranium"),
    ("Ranunculus", "buttercup"), ("Aquilegia", "columbine"), ("Echinacea", "coneflower"),
    ("Rudbeckia", "black-eyed susan"), ("Clematis", "clematis"), ("Wisteria", "wisteria"),
    ("Passiflora", "passion flower"), ("Strelitzia", "bird of paradise flower"), ("Protea", "protea"),
    ("Gardenia", "gardenia"), ("Ipomoea", "morning glory"), ("Allium", "allium"), ("Lantana", "lantana"),
    ("Nerium", "oleander"), ("Zantedeschia", "calla lily"), ("Anthurium", "anthurium"),
    ("Begonia", "begonia"), ("Cyclamen", "cyclamen"), ("Fuchsia", "fuchsia"), ("Hemerocallis", "daylily"),
    ("Agapanthus", "agapanthus"), ("Dianthus", "carnation"), ("Antirrhinum", "snapdragon"),
    ("Salvia", "salvia"), ("Primula", "primrose"), ("Galanthus", "snowdrop"),
    ("Convallaria", "lily of the valley"), ("Ixora", "ixora"),
]

DOMAINS = {
    "landscapes": {
        "noun": "natural landscapes",
        "definition": (
            "Outdoor natural scenery where land, water and sky are the subject: mountains, lakes, "
            "rivers, forests, coasts, deserts, fields, waterfalls, glaciers, seen from the ground or "
            "from the air. Small human traces (a path, a fence, a boat, a cabin) may appear, but "
            "people, animals, buildings, vehicles and city streets must not be the main subject. "
            "Photographs only: no paintings, drawings, maps or text overlays."
        ),
        "sources": {
            "wikimedia": {"queries": LANDSCAPE_WIKI_QUERIES, "per_query": 700},
            "unsplash": {"keywords": [
                "landscape", "mountain", "mountain range", "lake", "waterfall", "valley", "canyon",
                "desert", "dune", "beach", "coast", "shoreline", "cliff", "glacier", "volcano",
                "forest", "hill", "meadow", "river", "fjord", "scenery", "highland", "snow mountain",
            ]},
            "openimages": {"labels": [
                "Natural landscape", "Landscape", "Mountain", "Mountain range", "Lake", "Waterfall",
                "Valley", "Glacier", "Canyon", "Desert", "Beach", "Coast", "Fjord", "Cliff", "Meadow",
                "Grassland", "Dune", "Volcano", "Highland", "Wilderness", "Badlands", "River", "Tarn",
                "Prairie", "Plateau", "Escarpment", "Aurora", "Fell", "Loch", "Mountain pass", "Summit",
                "Ridge", "Massif", "Alps", "Reservoir", "Stream", "Rapid", "Wetland", "Marsh",
                "Savanna", "Steppe", "Tundra", "Ice cap", "Forest",
            ], "max": 30000},
        },
        "clip": {
            "positive": [
                "a photo of a natural landscape", "a scenic photo of mountains",
                "a photo of a lake surrounded by nature", "a photo of a beach and the sea",
                "a photo of a forest", "a photo of a desert", "a photo of a waterfall",
                "a photo of a valley with hills", "a photo of a field under the sky",
                "an aerial photo of natural scenery", "a photo of a snowy landscape",
                "a photo of the night sky over a landscape", "a photo of a river in the wilderness",
            ],
            "negative": [
                "a photo of a person", "a photo of a group of people", "a selfie",
                "a photo of a city street", "a photo of buildings", "a photo of a house",
                "a photo of a room interior", "a photo of an animal", "a photo of a bird",
                "a close-up photo of a flower", "a close-up photo of leaves or a plant",
                "a photo of a car", "a photo of a boat", "a photo of food",
                "a painting", "a drawing or illustration", "a map", "a diagram or chart",
                "a screenshot", "an image with a lot of text", "a poster or sign",
                "an old scanned photograph", "a photo of a statue or monument",
            ],
        },
        "caption": {
            "subject": "a natural landscape",
            "example": "a snowy mountain behind a calm lake at sunset",
        },
    },
    "flowers": {
        "noun": "flowers",
        "definition": (
            "Photographs in which flowers are the main subject: single blooms and close-ups, "
            "blossoming branches, bouquets, flowers in vases or pots, flower beds, gardens and "
            "flower fields. Insects on a flower are allowed; people, buildings, landscapes without "
            "visible blooms, leaves-only plants, fruit, artificial or printed flowers, paintings, "
            "herbarium sheets and text overlays are out of scope."
        ),
        "sources": {
            "inat": {"taxa": FLOWER_INAT_TAXA, "per_taxon": 250, "wild_per_month": 700},
            "wikimedia": {"queries": FLOWER_WIKI_QUERIES, "per_query": 400},
            "unsplash": {"keywords": [
                "flower", "flowers", "rose", "tulip", "sunflower", "daisy", "blossom", "bouquet",
                "orchid", "lily", "peony", "lavender", "petal", "bloom", "cherry blossom", "poppy",
                "flower bouquet", "hibiscus", "lotus",
            ]},
            "openimages": {"labels": [
                "Flower", "Rose", "Sunflower", "Tulip", "Lily", "Bouquet", "Flower Arranging",
                "Floristry", "Petal", "Wildflower", "Garden roses", "Orchid", "Daisy", "Sacred lotus",
                "Cut flowers", "Blossom", "Moth orchid", "Peony", "Daylily", "Hibiscus", "Poppy",
                "Dahlia", "Cherry blossom", "Hyacinth", "Magnolia", "Camellia", "Hydrangea",
                "Bluebonnet", "Lupin", "Crocus", "Bellflower",
            ], "max": 25000},
        },
        "clip": {
            "positive": [
                "a photo of a flower", "a close-up photo of a flower", "a photo of a bouquet of flowers",
                "a photo of flowers in a vase", "a photo of a field of flowers",
                "a photo of a flowering plant", "a photo of blossoms on a tree branch",
                "a photo of a flower garden", "a photo of a potted flowering plant",
                "a photo of a bee on a flower",
            ],
            "negative": [
                "a photo of a person", "a photo of a group of people", "a selfie",
                "a photo of a person holding flowers", "a wide landscape photo of mountains",
                "a photo of a building", "a photo of a room interior", "a photo of a city street",
                "a photo of green leaves without flowers", "a photo of a tree", "a photo of grass",
                "a close-up photo of an insect", "a photo of a bird", "a photo of fruit",
                "a photo of a mushroom", "a photo of a cake", "a herbarium specimen",
                "a painting of flowers", "a drawing or illustration", "a floral pattern on fabric",
                "a screenshot", "an image with a lot of text", "a poster or sign", "a map",
            ],
        },
        "caption": {
            "subject": "flowers",
            "example": "a pink rose with water drops on its petals",
        },
    },
}


def get_domain(name):
    if name not in DOMAINS:
        raise SystemExit(f"unknown domain {name!r}; choose from {sorted(DOMAINS)}")
    return DOMAINS[name]
