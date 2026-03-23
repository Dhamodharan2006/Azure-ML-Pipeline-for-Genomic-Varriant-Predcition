# 727823tuam010
import argparse, os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import LabelEncoder

print(f"Roll No: 727823tuam010 | Timestamp: {datetime.now()}")
print("STAGE 1: Data Preparation Started")

parser = argparse.ArgumentParser()
parser.add_argument("--output_path", type=str)
args = parser.parse_args()

np.random.seed(42)
n = 500
chromosomes   = [str(i) for i in range(1,23)] + ['X','Y']
variant_types = ['SNP','INDEL','MNV','DEL','INS']
genes         = ['BRCA1','BRCA2','TP53','EGFR','KRAS','PTEN','APC','MLH1','MSH2','VHL']
consequence   = ['missense','synonymous','nonsense','frameshift','splice_site','intergenic']
impact_labels = ['HIGH','MODERATE','LOW','MODIFIER']

data = {
    'chromosome':         np.random.choice(chromosomes, n),
    'position':           np.random.randint(1000, 250000000, n),
    'variant_type':       np.random.choice(variant_types, n),
    'gene_name':          np.random.choice(genes, n),
    'consequence':        np.random.choice(consequence, n),
    'af_population':      np.round(np.random.uniform(0.0001, 0.5, n), 4),
    'cadd_score':         np.round(np.random.uniform(0, 40, n), 2),
    'sift_score':         np.round(np.random.uniform(0, 1, n), 4),
    'polyphen_score':     np.round(np.random.uniform(0, 1, n), 4),
    'conservation_score': np.round(np.random.uniform(0, 1, n), 4),
    'exon_number':        np.random.randint(1, 30, n),
    'depth_coverage':     np.random.randint(10, 1000, n),
    'quality_score':      np.round(np.random.uniform(20, 100, n), 1),
    'impact':             np.random.choice(impact_labels, n, p=[0.15,0.35,0.35,0.15])
}

df = pd.DataFrame(data)
print(f"Dataset shape: {df.shape}")
print(f"Target distribution:\n{df['impact'].value_counts()}")

le = LabelEncoder()
for col in ['chromosome','variant_type','gene_name','consequence']:
    df[col] = le.fit_transform(df[col])

df['impact_encoded'] = df['impact'].map({'HIGH':3,'MODERATE':2,'LOW':1,'MODIFIER':0})
df.drop(columns=['impact'], inplace=True)

os.makedirs(args.output_path, exist_ok=True)
df.to_csv(os.path.join(args.output_path, "genomic_clean.csv"), index=False)
print(f"Cleaned data saved successfully!")
print(f"Roll No: 727823tuam010 | Stage 1 COMPLETE | {datetime.now()}")
