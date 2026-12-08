"""Use official acquisition without overwriting any frozen G1 manifest."""
import argparse
from pathlib import Path
from src.data import acquire


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=['uci_har','pamap2'])
    args=parser.parse_args()
    acquire.OUTPUT=Path('.tools/recovery/acquisition')
    acquire.acquire(args.dataset)
