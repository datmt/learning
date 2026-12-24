#!/usr/bin/env bash
# Usage: run.sh <stage>   stages: up | config | load | pause | metrics | down | redact
# Needs AWS_* env from a leased datmt-aws-lab lab:run lease (us-east-1 only) and docker (postgres:17 image for psql/pgbench).
# Stages are split over two leases on purpose: the whole lab is longer than one 1h lease. `down` is always run last.
# Raw output goes to files in this directory; the DB password lives outside the repo ($PWFILE) and is never printed.
set -uo pipefail
export AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
SLUG=aurora-acu; CL=aurora-acu; DBI=aurora-acu-1; SGN=aurora-acu-sg; SUBG=aurora-acu-subnets
PWFILE=${PWFILE:-${XDG_RUNTIME_DIR:-/tmp}/aurora-acu.pw}
cd "$(dirname "$0")"
log()  { echo "[$(date -u +%FT%TZ)] $*" | tee -a run.log; }
mark() { printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$*" | tee -a events.tsv >/dev/null; log "MARK $*"; }
aws()  { command aws "$@" 2>>run.err; }
[ -f state.env ] && . ./state.env
save() { echo "$1=$2" >> state.env; }

endpoint() { aws rds describe-db-clusters --db-cluster-identifier $CL --query 'DBClusters[0].Endpoint' --output text; }
psqlx() {  # psqlx <psql args...>
  PGPASSWORD=$(cat "$PWFILE") docker run --rm --network host -e PGPASSWORD postgres:17 \
    psql "host=$EP user=labadmin dbname=postgres sslmode=require connect_timeout=${CT:-120}" -X -q "$@"
}
pgb() {  # pgb <pgbench args...>
  PGPASSWORD=$(cat "$PWFILE") docker run --rm --network host -v "$PWD:/w:ro" -e PGPASSWORD postgres:17 \
    pgbench -h "$EP" -U labadmin -d postgres "$@"
}
setcap() { # setcap <min> <max> [secs_until_pause]
  local sc="MinCapacity=$1,MaxCapacity=$2"; [ -n "${3:-}" ] && sc="$sc,SecondsUntilAutoPause=$3"
  aws rds modify-db-cluster --db-cluster-identifier $CL --serverless-v2-scaling-configuration "$sc" --apply-immediately \
    --query 'DBCluster.ServerlessV2ScalingConfiguration' --output json | tee -a scaling-changes.log
}
settings() { psqlx -At -F ' | ' -c "select now(), current_setting('shared_buffers'), current_setting('max_connections'), current_setting('effective_cache_size'), current_setting('work_mem')"; }

up() {
  mark up-start
  MYIP=$(curl -s --max-time 10 https://checkip.amazonaws.com | tr -d '\n'); save MYIP "$MYIP"
  [ -f "$PWFILE" ] || { umask 077; openssl rand -hex 16 > "$PWFILE"; }
  aws sts get-caller-identity --query Account --output text > account.txt
  # The sandbox default VPC has no internet gateway (see failed-attempt1/), so build a small tagged lab VPC.
  T="Key=lab-run,Value=$SLUG"
  tags() { echo "ResourceType=$1,Tags=[{Key=lab-run,Value=$SLUG},{Key=Name,Value=$SLUG}]"; }
  VPC=$(aws ec2 create-vpc --cidr-block 10.77.0.0/16 --tag-specifications "$(tags vpc)" --query Vpc.VpcId --output text); save VPC "$VPC"
  aws ec2 modify-vpc-attribute --vpc-id $VPC --enable-dns-hostnames; aws ec2 modify-vpc-attribute --vpc-id $VPC --enable-dns-support
  IGW=$(aws ec2 create-internet-gateway --tag-specifications "$(tags internet-gateway)" --query InternetGateway.InternetGatewayId --output text); save IGW "$IGW"
  aws ec2 attach-internet-gateway --internet-gateway-id $IGW --vpc-id $VPC
  S1=$(aws ec2 create-subnet --vpc-id $VPC --cidr-block 10.77.1.0/24 --availability-zone us-east-1a --tag-specifications "$(tags subnet)" --query Subnet.SubnetId --output text)
  S2=$(aws ec2 create-subnet --vpc-id $VPC --cidr-block 10.77.2.0/24 --availability-zone us-east-1b --tag-specifications "$(tags subnet)" --query Subnet.SubnetId --output text)
  save S1 "$S1"; save S2 "$S2"; SUBNETS="$S1 $S2"
  RT=$(aws ec2 create-route-table --vpc-id $VPC --tag-specifications "$(tags route-table)" --query RouteTable.RouteTableId --output text); save RT "$RT"
  aws ec2 create-route --route-table-id $RT --destination-cidr-block 0.0.0.0/0 --gateway-id $IGW > /dev/null
  aws ec2 associate-route-table --route-table-id $RT --subnet-id $S1 > assoc1.json; aws ec2 associate-route-table --route-table-id $RT --subnet-id $S2 > assoc2.json
  for f in vpcs subnets route-tables internet-gateways; do aws ec2 describe-$f --filters Name=tag:lab-run,Values=$SLUG > describe-$f.json; done
  aws rds describe-db-engine-versions --engine aurora-postgresql --default-only > engine-default.json
  EV=$(python3 -c "import json;print(json.load(open('engine-default.json'))['DBEngineVersions'][0]['EngineVersion'])"); save EV "$EV"
  aws rds describe-orderable-db-instance-options --engine aurora-postgresql --engine-version "$EV" --db-instance-class db.serverless \
    --query 'OrderableDBInstanceOptions[0].{class:DBInstanceClass,azs:AvailabilityZones[].Name}' --output json > orderable-serverless.json
  log "engine version $EV; subnets: $SUBNETS"
  aws rds create-db-subnet-group --db-subnet-group-name $SUBG --db-subnet-group-description "$SLUG lab" --subnet-ids $SUBNETS --tags Key=lab-run,Value=$SLUG > subnetgroup.json
  SG=$(aws ec2 create-security-group --group-name $SGN --description "$SLUG lab" --vpc-id $VPC \
       --tag-specifications "ResourceType=security-group,Tags=[{Key=lab-run,Value=$SLUG}]" --query GroupId --output text); save SG "$SG"
  aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 5432 --cidr $MYIP/32 > sg-ingress.json
  mark create-cluster
  aws rds create-db-cluster --db-cluster-identifier $CL --engine aurora-postgresql --engine-version "$EV" \
    --master-username labadmin --master-user-password "$(cat $PWFILE)" \
    --db-subnet-group-name $SUBG --vpc-security-group-ids $SG --storage-encrypted --no-deletion-protection \
    --serverless-v2-scaling-configuration MinCapacity=0.5,MaxCapacity=8 --tags Key=lab-run,Value=$SLUG > create-cluster.json || { log "create-cluster FAILED"; return 1; }
  mark create-instance
  aws rds create-db-instance --db-instance-identifier $DBI --db-cluster-identifier $CL --engine aurora-postgresql \
    --db-instance-class db.serverless --publicly-accessible --tags Key=lab-run,Value=$SLUG > create-instance.json || { log "create-instance FAILED"; return 1; }
  aws rds wait db-instance-available --db-instance-identifier $DBI; mark instance-available
  aws rds describe-db-clusters --db-cluster-identifier $CL > describe-cluster.json
  aws rds describe-db-instances --db-instance-identifier $DBI > describe-instance.json
  EP=$(endpoint); save EP "$EP"
  psqlx -c "select version()" | tee version.txt
  log "up done"
}

config() {  # same workload-free query at fixed capacities: what does an ACU buy?
  mark config-start
  for C in 1 2 4 8; do
    mark "fixed-capacity-$C"
    setcap $C $C
    for i in $(seq 1 10); do { echo -n "cap=$C poll=$i | "; settings; } 2>&1 | tee -a settings-by-capacity.txt; sleep 15; done
    psqlx -At -c "select name, setting, unit from pg_settings where name in ('shared_buffers','max_connections','effective_cache_size','work_mem','maintenance_work_mem','max_worker_processes','max_parallel_workers')" > pg_settings-cap$C.txt
  done
  mark config-end
}

load() {
  mark load-start
  setcap 0.5 8; sleep 90
  { echo "idle:"; settings; } | tee -a load-settings.txt
  mark pgbench-init
  pgb -i -s 100 -I dtGvp 2>&1 | tee pgbench-init.txt
  mark load-16-clients
  pgb -c 16 -j 4 -T 180 -P 15 2>&1 | tee pgbench-16.txt
  mark load-64-clients
  pgb -c 64 -j 8 -T 180 -P 15 2>&1 | tee pgbench-64.txt
  mark cooldown-start
  for i in $(seq 1 12); do { echo -n "cooldown poll=$i | "; settings; } 2>&1 | tee -a load-settings.txt; sleep 30; done
  mark load-end
}

latest_cap() { aws cloudwatch get-metric-statistics --namespace AWS/RDS --metric-name ServerlessDatabaseCapacity \
    --dimensions Name=DBClusterIdentifier,Value=$CL --start-time $(date -u -d '-3 min' +%FT%TZ) --end-time $(date -u +%FT%TZ) --period 60 --statistics Average \
    --query 'sort_by(Datapoints,&Timestamp)[-1].Average' --output text; }
capwatch() { while true; do echo "$(date -u +%FT%TZ) latest_1min_capacity=$(latest_cap)"; sleep 30; done; }

load2() {  # CPU-bound rerun: start from the minimum, then step the load
  mark load2-start
  setcap 0.5 8
  for i in $(seq 1 30); do C=$(latest_cap); echo "$(date -u +%FT%TZ) waiting for scale-down: capacity=$C" | tee -a load2-wait.txt; [ "$C" = "0.5" ] && break; sleep 30; done
  capwatch >> load2-capwatch.txt & CW=$!
  sleep 60; mark load2-idle-baseline
  mark load2-4-clients;  pgb -n -f /w/cpu.sql -c 4  -j 4 -T 150 -P 30 2>&1 | tee pgbench2-4.txt
  mark load2-16-clients; pgb -n -f /w/cpu.sql -c 16 -j 4 -T 150 -P 30 2>&1 | tee pgbench2-16.txt
  mark load2-cooldown
  sleep 360
  kill $CW; mark load2-end
}

pause() {
  mark pause-start
  setcap 0 8 300
  aws rds describe-db-clusters --db-cluster-identifier $CL --query 'DBClusters[0].ServerlessV2ScalingConfiguration' > pause-scaling-config.json
  START=$(date -u +%s)
  for i in $(seq 1 30); do
    NOW=$(date -u +%FT%TZ)
    CAP=$(aws cloudwatch get-metric-statistics --namespace AWS/RDS --metric-name ServerlessDatabaseCapacity \
        --dimensions Name=DBClusterIdentifier,Value=$CL --start-time $(date -u -d '-3 min' +%FT%TZ) --end-time $NOW --period 60 --statistics Average \
        --query 'sort_by(Datapoints,&Timestamp)[-1].Average' --output text)
    ST=$(aws rds describe-db-instances --db-instance-identifier $DBI --query 'DBInstances[0].DBInstanceStatus' --output text)
    echo "$NOW elapsed=$(( $(date -u +%s)-START ))s instance_status=$ST latest_capacity=$CAP" | tee -a pause-poll.txt
    [ "$CAP" = "0.0" ] && { mark paused-seen; break; }
    sleep 30
  done
  mark resume-connect-start
  S=$(date +%s.%N); psqlx -At -c "select 1" ; E=$(date +%s.%N)
  echo "first connection after pause took $(echo "$E - $S" | bc) s" | tee resume-time.txt
  mark resume-connect-end
  S=$(date +%s.%N); psqlx -At -c "select 1"; E=$(date +%s.%N)
  echo "second connection took $(echo "$E - $S" | bc) s" | tee -a resume-time.txt
}

metrics() {
  T0=$(head -1 events.tsv | cut -f1); T1=$(date -u +%FT%TZ)
  for M in ServerlessDatabaseCapacity ACUUtilization; do
    aws cloudwatch get-metric-statistics --namespace AWS/RDS --metric-name $M --dimensions Name=DBClusterIdentifier,Value=$CL \
      --start-time $T0 --end-time $T1 --period 60 --statistics Average Maximum --output json > metric-$M.json
  done
  for M in FreeableMemory CPUUtilization DatabaseConnections; do
    aws cloudwatch get-metric-statistics --namespace AWS/RDS --metric-name $M --dimensions Name=DBInstanceIdentifier,Value=$DBI \
      --start-time $T0 --end-time $T1 --period 60 --statistics Average Maximum --output json > metric-$M.json
  done
  log "metrics saved $T0 .. $T1"
}

down() {
  mark down-start
  aws rds delete-db-instance --db-instance-identifier $DBI --skip-final-snapshot --delete-automated-backups > delete-instance.json && aws rds wait db-instance-deleted --db-instance-identifier $DBI && log "instance deleted"
  aws rds delete-db-cluster --db-cluster-identifier $CL --skip-final-snapshot > delete-cluster.json && aws rds wait db-cluster-deleted --db-cluster-identifier $CL && log "cluster deleted"
  aws rds delete-db-subnet-group --db-subnet-group-name $SUBG && log "subnet group deleted"
  for i in 1 2 3 4 5 6; do aws ec2 delete-security-group --group-id "$SG" && { log "sg deleted"; break; }; sleep 20; done
  for a in $(aws ec2 describe-route-tables --route-table-ids $RT --query 'RouteTables[0].Associations[].RouteTableAssociationId' --output text); do aws ec2 disassociate-route-table --association-id $a; done
  aws ec2 delete-route-table --route-table-id $RT && log "route table deleted"
  aws ec2 detach-internet-gateway --internet-gateway-id $IGW --vpc-id $VPC; aws ec2 delete-internet-gateway --internet-gateway-id $IGW && log "igw deleted"
  for s in $S1 $S2; do aws ec2 delete-subnet --subnet-id $s; done; log "subnets deleted"
  aws ec2 delete-vpc --vpc-id $VPC && log "vpc deleted"
  rm -f "$PWFILE"
  mark down-end
  log "leftovers (expect empty):"
  aws resourcegroupstaggingapi get-resources --tag-filters Key=lab-run,Values=$SLUG --query 'ResourceTagMappingList[].ResourceARN' --output json | tee leftovers-tagged.json
  aws rds describe-db-clusters --query "DBClusters[?DBClusterIdentifier=='$CL'].DBClusterIdentifier" --output json | tee leftovers-rds-clusters.json
  aws rds describe-db-instances --query "DBInstances[?DBInstanceIdentifier=='$DBI'].DBInstanceIdentifier" --output json | tee leftovers-rds-instances.json
  aws rds describe-db-subnet-groups --query "DBSubnetGroups[?DBSubnetGroupName=='$SUBG'].DBSubnetGroupName" --output json | tee leftovers-rds-subnetgroups.json
  aws rds describe-db-cluster-snapshots --query "DBClusterSnapshots[?DBClusterIdentifier=='$CL'].DBClusterSnapshotIdentifier" --output json | tee leftovers-rds-snapshots.json
  aws rds describe-db-cluster-automated-backups --query "DBClusterAutomatedBackups[?DBClusterIdentifier=='$CL'].DBClusterIdentifier" --output json | tee leftovers-rds-autobackups.json
  aws ec2 describe-security-groups --filters Name=tag:lab-run,Values=$SLUG --query 'SecurityGroups[].GroupId' --output json | tee leftovers-sg.json
  aws ec2 describe-vpcs --filters Name=tag:lab-run,Values=$SLUG --query 'Vpcs[].VpcId' --output json | tee leftovers-vpc.json
  aws ec2 describe-internet-gateways --filters Name=tag:lab-run,Values=$SLUG --query 'InternetGateways[].InternetGatewayId' --output json | tee leftovers-igw.json
  aws ec2 describe-subnets --filters Name=tag:lab-run,Values=$SLUG --query 'Subnets[].SubnetId' --output json | tee leftovers-subnets.json
  aws ec2 describe-route-tables --filters Name=tag:lab-run,Values=$SLUG --query 'RouteTables[].RouteTableId' --output json | tee leftovers-rt.json
}

redact() {  # run after the lab, on the evidence in this directory
  ACCT=$(cat account.txt 2>/dev/null); IP=$(grep ^MYIP state.env | cut -d= -f2)
  for f in $(ls | grep -v -e '^run.sh$'); do
    [ -f "$f" ] && sed -i -e "s/${ACCT:-NOACCT}/111122223333/g" -e "s/${IP:-NOIP}/203.0.113.10/g" "$f"
  done
  rm -f account.txt; sed -i 's/^EP=.*/EP=<cluster-endpoint>/' state.env
}

"$@"
