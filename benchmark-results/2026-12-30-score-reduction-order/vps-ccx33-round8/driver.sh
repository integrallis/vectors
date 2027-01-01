set -e
cd /root/work/vectors
ARMS="main=3dd5b659fb205c4eaec88f4b4d72aa873b90c768 det=3dd5b659fb205c4eaec88f4b4d72aa873b90c768 default=3dd5b659fb205c4eaec88f4b4d72aa873b90c768" ROUNDS=3 FORKS=5 bash /root/work/run-arms-old.sh /root/work/outA
ARMS="mainA=3dd5b659fb205c4eaec88f4b4d72aa873b90c768 mainB=3dd5b659fb205c4eaec88f4b4d72aa873b90c768 default=7eb8b82d3c622ea3dc251836d989daeca6fc8aa9 det=7eb8b82d3c622ea3dc251836d989daeca6fc8aa9@-Dvectors.deterministicScores=true" ROUNDS=3 FORKS=5 bash benchmark-results/2026-12-30-score-reduction-order/run-arms.sh /root/work/outB
touch /root/work/ALLDONE
