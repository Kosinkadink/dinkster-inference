"""Convert user-supplied local released MAGI-2 safetensors shards on CPU."""

import argparse

from dinkster_inference.magi2_packed import convert_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", help="Local model.safetensors.index.json")
    parser.add_argument("output", help="Dedicated output directory")
    parser.add_argument("--encoding", choices=("int8-row", "nvfp4"), default="int8-row")
    parser.add_argument("--experts-per-part", type=int, default=64)
    parser.add_argument("--max-part-mib", type=int, default=256)
    parser.add_argument("--max-working-mib", type=int, default=256)
    args = parser.parse_args()
    convert_checkpoint(args.index, args.output, encoding=args.encoding,
                       experts_per_part=args.experts_per_part,
                       max_part_bytes=args.max_part_mib << 20,
                       max_working_bytes=args.max_working_mib << 20)


if __name__ == "__main__":
    main()
