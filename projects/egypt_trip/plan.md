# 이집트 여행 페이지 편집 가이드

페이지(`/projects/egypt_trip/`)는 데이터 파일 두 개로 만들어집니다. 이 문서는 고치는 방법만 설명합니다.

- [`_data/egypt_trip.yml`](../../_data/egypt_trip.yml): 일정, 지도 장소, 동선, 예약 정보, 체크리스트
- [`_data/egypt_trip_places.yml`](../../_data/egypt_trip_places.yml): 장소 카드(사진·설명·입장료·알아둘 점), 일정표와 안 맞는 부분, 입장료 합계

## 화면 구성

한 페이지를 위에서 아래로 읽는 구성입니다.

| 영역 | 내용 | 데이터 |
| --- | --- | --- |
| 머리말 | 제목과 요약 | `egypt_trip.yml`의 `trip` |
| 지금 | 지금·다음 일정, 여행 진행 막대, 세 나라 시각 | `days`, `trip.regions`, `trip.clocks` |
| 일정표와 안 맞는 부분 | 운영시간과 일정이 겹치는 곳 | `egypt_trip_places.yml`의 `checks` |
| 동선 | 여행 전체 지도와 도시 흐름 | `journey`, `hubs`, `paths` |
| 거르기·날짜 이동 | 추천도 버튼, 날짜 바로가기 (위에 붙어 따라옴) | `ratings`, `days` |
| 한눈에 보기 | 날짜별 장소 이름 | `places` |
| 날짜별 일정 | 장소 카드 + 이동·식사 같은 얇은 줄 + 접힌 '이날 지도' + 메모 | `days`, `places`, `stops` |
| 준비 | 입장료 합계, 예약 정보, 체크리스트 | `fees`, `bookings`, `checklist` |
| 출처 | 일정·교통 / 장소 정보 | 두 파일의 `sources` |

## 일정 항목 고치기 (`egypt_trip.yml`)

```yml
- id: d3-gem
  start: '2026-11-20T13:30:00+02:00'   # 지금/다음 계산용
  end: '2026-11-20T17:30:00+02:00'
  departAt: '2026-11-20T13:00:00+02:00' # 있으면 '몇 분 뒤 출발'로 셈
  time: '13:30'                        # 화면에 보이는 현지 시각
  until: '17:30'
  title: 대이집트박물관 (GEM)
  place: 대이집트박물관
  kind: visit                          # flight, train, move, meal, stay, visit, seminar
  stops: [gem]                         # '지도에서 보기'로 보여 줄 장소
  tags: [13:00–15:00 입장 슬롯]
  text: 투탕카멘관과 대계단
```

- 시각에는 꼭 따옴표를 붙입니다. 따옴표가 없으면 Jekyll이 `05:00`을 숫자로 읽습니다.
- 시간대: 영국 `+00:00`, 아테네·이집트 `+02:00`. 영국 시간 일정에는 `zone: 영국 시간`을 붙입니다.
- `minor: true`는 식사·체크인처럼 작게, `highlight: true`는 발표처럼 강조해서 보여 줍니다.
- 길찾기 버튼은 `directions`(출발·도착 장소 ID와 이동 수단)가 있으면 길찾기, 없으면 첫 번째 `stops` 장소를 지도 앱으로 엽니다.
- 장소 카드가 붙은 일정 항목은 카드로 보이고, `text`와 `tags`는 카드 아래 '일정 메모'로 나옵니다.

## 장소 카드 고치기 (`egypt_trip_places.yml`)

```yml
- id: karnak                 # 카드 주소는 #p-karnak
  name: 카르낙 신전
  en: Karnak Temple Complex
  rating: must               # must 꼭 가기, rec 추천, opt 시간 되면, skip 빼도 됨
  event: d8-karnak           # 붙일 일정 항목 id. 카드의 시각은 이 항목에서 가져옴
  whenNote: 사카라 안        # (선택) 시각 옆에 덧붙일 말
  lead: 한 줄 요약
  desc: 설명 한 문단
  facts:
  - label: 입장료
    value: EGP 600 (₩15,000)
  tips:
  - text: 알아둘 점
  - text: 일정과 겹치는 문제
    flag: 일정 확인          # 있으면 주황 상자로 강조
  photos:                    # 위키미디어 공용 사진 1–2장. 저작자와 라이선스를 꼭 같이 적기
  - src: https://upload.wikimedia.org/...
    page: https://commons.wikimedia.org/wiki/File:...
    author: 저작자
    license: CC BY 4.0
```

- 한 일정 항목에 카드를 여러 장 붙일 수 있습니다(예: 사카라 + 세라페움). 순서는 파일에 적힌 순서입니다.
- 일정에서 장소를 빼면 그 카드도 이 파일에서 지웁니다. `event`가 없는 일정 항목을 가리키면 카드가 보이지 않습니다.
- 비용에는 원화를 같이 적습니다. 파일 맨 위 주석에 쓴 환율을 씁니다.

## 지도 장소 추가하기 (`egypt_trip.yml`)

1. `stops`에 장소를 추가합니다. `hub`에는 도시 ID(`athens`, `cairo`, `aswan`, `luxor`, `hurghada` 등)를 넣습니다.
2. 그날 `days[].stops`에 ID를 넣습니다. 지도 번호는 이 순서대로 붙습니다.
3. 일정 항목의 `stops`에 같은 ID를 넣습니다.

공항끼리(`kind: airport`)는 점선 곡선, 역끼리(`kind: station`)는 철길로 그려집니다.

## 예약 번호 채우기

`bookings`에서 `value: ''`인 칸을 채웁니다. 빈 칸은 화면에 '아직 없음'으로 나옵니다. `copy: true`면 복사 버튼이 생깁니다. 저장소와 사이트가 공개라서 여기 적은 값은 누구나 볼 수 있습니다.

## 잠금

`access.hash`에 6자리 숫자의 SHA-256 값을 넣으면 페이지를 열 때 번호를 묻습니다. 비워 두면 잠금이 없습니다. 잠금은 화면만 가리고, 일정 데이터는 `trip-data.js`에서 그대로 읽힙니다.

```bash
printf '123456' | shasum -a 256
```

## 확인

```bash
make check
make build
```
