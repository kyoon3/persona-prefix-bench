# AWS GPU 준비 (g6.xlarge, 서울 리전)

비용이 드는 작업이라 계정 작업은 직접 한다. Claude Code는 인스턴스 안에서 실험을 돌리고 결과를 정리한다.

## 0. 비용 감
- g6.xlarge: 4 vCPU, 16 GiB RAM, NVIDIA L4 1장(24GB). 서울 on-demand 약 $0.99/시간 (2026-11 확인, doit.com 등 집계 기준. 콘솔 가격이 우선).
- 실험 전체 3~4시간 예상 → 수 달러. **켜둔 채로 잊으면 하루 약 $24.**
- 먼저 Billing → Budgets에서 월 $20 같은 예산 알림을 걸어 둔다.

## 1. GPU 할당량 요청 (하루 전에)
- 새 계정은 `Running On-Demand G and VT instances` 기본값이 0이라 GPU 인스턴스를 못 띄운다.
- Service Quotas → Amazon EC2 → 리전 **아시아 태평양(서울) ap-northeast-2** 확인 → `Running On-Demand G and VT instances` → 값 4 이상(여유 있게 8) 요청.
- Spot용 `All G and VT Spot Instance Requests`는 별도 항목이다. on-demand로 띄울 거면 위 항목을 올려야 한다.
- 승인까지 걸리는 시간은 경우마다 다르다.

## 1.5 CLI 전용 신원 (2026-11-27 생성)
- IAM 사용자 `persona-bench` + 관리형 정책 `PersonaBenchLeastPrivilege` (원본: `infra/persona-bench-iam-policy.json`).
- 허용 범위: 서울 리전만. `g6.xlarge` + 태그 `Project=persona-prefix-bench`인 인스턴스만 생성·중지·종료. 키 페어·보안 그룹 생성. 쿼터·예산·AMI 조회. 그 외(IAM, 결제 변경, 다른 인스턴스)는 막힘.
- 로컬 프로필: `aws configure --profile persona-bench` (액세스 키는 경택이 콘솔에서 직접 발급·입력). 명령마다 `--profile persona-bench`.
- 실험 끝나면 액세스 키 비활성화/삭제.
- 2026-11-27 dry-run 검증: g6.xlarge+태그만 허용, 태그 없음·다른 유형(g6.2xlarge, t3.micro)·다른 리전·IAM·쿼터 요청은 거부 (7/7 기대대로).
- AMI는 SSM 공개 파라미터로 찾는다: `/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.12-ubuntu-24.04/latest/ami-id` (11/27 기준 `ami-057ab779964e31b4e`, 실행 당일 다시 조회).
- 인스턴스 생성 시 `--tag-specifications 'ResourceType=instance,Tags=[{Key=Project,Value=persona-prefix-bench}]'` 필수 (없으면 정책이 거부).

## 2. 인스턴스 생성
- EC2 → 인스턴스 시작
  - 이름: `persona-prefix-bench`
  - AMI: "Deep Learning" 검색 → NVIDIA 드라이버가 포함된 Ubuntu 기반 Deep Learning AMI(PyTorch) 선택. 정확한 이름은 시점마다 바뀌니 최신 것.
  - 인스턴스 유형: `g6.xlarge`
  - 키 페어: 새로 만들고 .pem 보관
  - 네트워크: 보안 그룹 인바운드는 **SSH(22) 내 IP만**. 8000 포트는 열지 않는다(서버는 인스턴스 안에서만 호출).
  - 스토리지: 루트 100 GiB gp3 (모델 약 15GB + 패키지)
- 시작 후 퍼블릭 IP 확인

## 3. 접속과 환경
```bash
# 인스턴스에 GitHub 토큰을 두지 않으려고 로컬에서 코드만 복사한다:
rsync -av -e "ssh -i ~/.ssh/persona-bench.pem" --exclude .git --exclude results --exclude .memsearch \
  ~/career-2026/persona-prefix-bench/ ubuntu@<PUBLIC_IP>:~/persona-prefix-bench/
ssh -i ~/.ssh/persona-bench.pem ubuntu@<PUBLIC_IP>
cd persona-prefix-bench && bash scripts/setup_instance.sh   # nvidia-smi, venv, 패키지, 모델 사전 다운로드
```
- 오래 걸리는 실행은 `tmux` 안에서 돌린다(접속이 끊겨도 계속 돈다).

## 4. 끝나면 반드시
- 결과를 로컬로 가져오기: `scp -i ... -r ubuntu@<IP>:~/persona-prefix-bench/results ./`
- **인스턴스 중지(Stop) 또는 종료(Terminate)**. 중지해도 EBS 스토리지 요금은 조금 나간다. 다시 안 쓸 거면 종료.
