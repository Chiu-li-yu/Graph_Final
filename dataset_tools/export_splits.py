"""Export the six fixed split tables for use with any research framework."""
import csv
from pathlib import Path
if __package__:
    from .data import build_split, load_synthesis_statistics
    from .prepare_data import OPENABC_DIR
else:
    from data import build_split, load_synthesis_statistics
    from prepare_data import OPENABC_DIR



def export_splits(destination=None):
    destination = Path(destination) if destination else OPENABC_DIR / 'splits'
    stats=load_synthesis_statistics()
    for split in ['set1','set2']:
        data=build_split(split,stats)
        folder=destination/split
        folder.mkdir(parents=True,exist_ok=True)
        for role in ['train','val','test']:
            with (folder/(role+'.csv')).open('w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['design','syn_id','and_count','label'])
                for design_id,syn_id,label in zip(getattr(data,role+'_design').tolist(),
                                                 getattr(data,role+'_syn').tolist(),
                                                 getattr(data,role+'_y').tolist()):
                    design=data.designs[design_id]
                    writer.writerow([design,syn_id,stats[design][0][syn_id],label])
    return destination


if __name__ == '__main__':
    print(export_splits())
