# 여행 지갑 (/projects/egypt_trip/wallet/)

이집트 여행 페이지 아래에 둔 지갑이다. 탑승권·입장권·버스표의 QR/바코드와 숙소·투어 예약번호를 모았다. 사이트에는 비밀번호로 암호화한 `projects/egypt_trip/wallet/vault.bin`만 올라가고, 원본은 저장소에 넣지 않는다.

여행 페이지 잠금(`projects/egypt_trip/assets/js/trip-access.js`)은 같은 비밀번호로 이 vault를 풀어 보는 방식으로 확인한다. 빠른 해시를 게시하지 않기 위해서다. 여행 페이지 잠금은 화면만 가리고 일정 내용은 `trip-data.js`와 HTML에 그대로 있다. 한 번 풀면 AES 키를 그 탭의 sessionStorage(`egypt-trip-key`)에 두어 여행 페이지와 지갑을 오갈 때 다시 묻지 않는다.

## 파일

| 경로 | 내용 | 커밋 |
| --- | --- | --- |
| `_wallet/wallet.json` | 항목·예약번호 원본 | 안 함 (`.gitignore`, Jekyll도 `_` 폴더라 무시) |
| `_wallet/files/` | 바코드 PNG, 원본 페이지 이미지, 내려받기용 원본 PDF | 안 함 |
| `projects/egypt_trip/wallet/vault.bin` | `make wallet`이 만든 암호문 (PBKDF2-SHA256 60만 회 → AES-256-GCM) | 함 |
| `projects/egypt_trip/wallet/index.html` | 잠금 화면, 카드 목록, 전체 화면 바코드, 이 기기에만 저장하는 ‘추가’ | 함 |
| `projects/egypt_trip/assets/js/trip-wallet.js` | 여행 페이지에서 지갑을 오른쪽 서랍으로 띄움 (`wallet/?embed`를 iframe으로, `#wallet`이면 바로 열림) | 함 |
| `projects/egypt_trip/sw.js` | 여행 페이지와 지갑의 오프라인 사본(vault는 암호문 그대로 캐시) | 함 |
| `scripts/wallet/build.mjs` | 암호화 스크립트 (Node 내장 WebCrypto만 사용) | 함 |

## 항목 추가·수정

1. 원본(PDF, 앱 탑승권 캡처, 항공사 모바일 탑승권 페이지)에서 바코드를 잘라 흑백 PNG로 `_wallet/files/`에 둔다. 바코드는 다시 만들지 말고 원본을 자른다. 탑승권은 종이용 PDF417보다 항공사 모바일 탑승권의 정사각형 코드(보통 Aztec)를 쓴다. 원본 페이지는 폭 1,000px 안팎 PNG(16색)나 JPEG로 둔다.
2. `_wallet/wallet.json`의 `items`에 항목을 넣는다. 필드: `id`, `kind`(`flight`·`bus`·`ticket`), `label`, `title`, `sub`, `when`(표시용 현지 시각), `start`·`end`(시간대가 붙은 ISO, 지난 항목 판정), `chip`, `pending`(탑승권이 아직 없을 때), `fields`(`[이름, 값]`), `note`, `code`(`file`, `format`: `QR`·`AZTEC`·`PDF417`), `pages`(`label`, `file`), `files`(`label`, `file`, `name`: 원본 PDF를 그대로 넣어 ‘보내기’(공유 시트)·‘받기’(내려받기) 버튼으로 꺼낼 때), `links`(`label`, `url`). 숙소·투어 번호는 `refs`에 둔다.
3. `make wallet`으로 다시 암호화한다. 비밀번호는 입력받거나 `WALLET_PASSWORD` 환경 변수로 넘긴다. 비밀번호는 저장소·문서·커밋 메시지에 적지 않는다.
4. `projects/egypt_trip/wallet/vault.bin`만 커밋한다.

- salt는 빌드 사이에 유지된다. 폰에서 ‘추가’로 넣은 항목은 같은 키로 암호화되기 때문이다.
- 비밀번호를 바꿀 때는 `make wallet ARGS=--new-salt`. 이전 비밀번호로 폰에 저장한 항목은 열리지 않으니 지우고 다시 넣는다.
- 바코드가 읽히는지 확인할 때는 바코드 PNG를 zxing 등으로 디코드해 원본 PDF의 값과 비교한다.

## 여행 경비

지갑의 ‘여행 경비’ 구역은 `_wallet/wallet.json`의 `expenses`로 그린다. 카드 사용 내역이라 공개되는 여행 페이지(`_data/egypt_trip*.yml`, `trip-data.js`)에는 넣지 않고 이 vault 안에만 둔다. `expenses`가 없으면 구역이 숨겨진다.

| 키 | 내용 |
| --- | --- |
| `asOf`, `basis` | 기준일(`YYYY-MM-DD`)과 출처 설명 한 줄 |
| `summary` | `total`(이용금액 합계), `first`(첫 회차 납부), `remaining`(남은 할부), `cards`(`name`, `amount`) |
| `regions` | `name`(`영국`·`아테네`·`이집트`, 색과 거르기 버튼), `hint` |
| `categories` | `name`, `amount` (분류별 막대) |
| `billing` | `date`, `card`, `amount`, `desc` (청구 일정, 오늘 이후 첫 줄에 ‘다음’ 표시) |
| `rows` | `date`·`time`(결제한 곳의 현지 시각, 시간순), `region`, `title`, `category`, `amount`, `first`(할부면 1회차 원금), `card`, `method`, `bill`, `merchant`(카드 앱 표기), `note` |
| `notes` | 참고 문장 목록 |

원본은 Claude 시트 ‘이집트·아테네 여행 카드 지출’이다. 시트를 고친 뒤에는 `summary`·`categories`·`billing` 합계가 `rows`와 맞는지 확인하고 `make wallet`으로 다시 암호화한다.
