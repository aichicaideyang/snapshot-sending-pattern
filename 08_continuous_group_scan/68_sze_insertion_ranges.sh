#!/bin/sh
set -eu
input=${1:-results/68_sze_neighbor_interruptions/2/by_inserted_count.csv}

awk -F, 'NR>1 {
    n+=$3
    for(i=1;i<=6;i++)
        if($1>=12*i && $1<=13*i){
            a[i]+=$3
            hit+=$3
        }
    if($1>78) tailn+=$3
}
END {
    if(n){
        for(i=4;i<=6;i++)
            printf "%d-%d %.2f%%\n",12*i,13*i,100*a[i]/n
        printf "off-band <=78 %.2f%%, >78 %.2f%%\n",100*(n-hit-tailn)/n,100*tailn/n
    } else {
        print "No interruptions to summarize."
    }
}' "$input"
