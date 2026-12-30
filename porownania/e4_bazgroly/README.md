# E4: Bazgroły (Quick, Draw!)

## Pytanie

Czy ewolucja radzi sobie z dużym, trudnym zadaniem: prawdziwymi bazgrołami ludzi i siecią o ponad 50 tysiącach wag?

## Ustawienia

| | |
|---|---|
| Dane | 10 000 rysunków z gry Quick, Draw!, po 1000 na rzecz, obrazki 28 na 28 punktów |
| Rzeczy | kot, pies, ryba, motyl, rower, samolot, auto, dom, drzewo, gitara |
| Podział | 6000 do nauki, 2000 do walidacji, 2000 do testu |
| Sieć | 784 wejścia, dwie warstwy ukryte (64 i 32 neurony, tanh), 10 wyjść = 52 650 wag |
| Gradient | Adam; SGD |
| Ewolucja | algorytm genetyczny (populacja 50, elita 2, turniej 3); strategia ewolucyjna (50 kopii, szum 0,05) |
| Strojenie | po 5 wartości na metodę, 3 osobne ziarna, wybór według walidacji |
| Budżet | 10 000 ewaluacji na metodę |
| Powtórzenia | 10, każde z innym podziałem danych; w danym powtórzeniu wszystkie metody dostają ten sam podział |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Odpowiedzi sieci na przykładowe rysunki](przyklady.png)

![Trafność na danych testowych](trafnosc.png)

![Pomyłki](pomylki.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Gradient (SGD) | Ewolucja (GA) | Strategia ewolucyjna |
|---|---|---|---|---|
| Trafność na teście (średnia) | **75,5%** | 74,5% | 57,6% | 67,6% |
| Trafność na teście (najgorsze powtórzenie) | 73,8% | 73,0% | 55,9% | 65,8% |
| Ewaluacje do 50% (mediana) | do 50 | do 50 | 5125 | 2250 |
| Ewaluacje do 65% (mediana) | do 50 | do 50 | nie osiągnięto | 6825 |
| Czas do 50% | do 0,7 s | do 0,8 s | ok. 42 s | ok. 18 s |
| Najlepszy próbny egzamin (mediana ewaluacji) | 50 | 350 | 9875 | 10 000 |
| Czas całego budżetu | ok. 148 s | ok. 155 s | ok. 83 s | ok. 81 s |

Zgadywanie na ślepo daje 10%. Czas do 50% to przeliczenie z czasu całego budżetu na jednym rdzeniu procesora. Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **Obie wersje gradientu wygrały z obiema ewolucjami w każdym z 10 powtórzeń:** o 7–8 punktów procentowych ze strategią ewolucyjną i o 17–18 z algorytmem genetycznym. Potwierdza to też ostrożniejszy test t (p < 0,001). To zgadza się z hipotezą H1.
- Na łatwiejszych cyfrach strategia ewolucyjna dorównywała gradientowi nawet przy 38 410 wagach ([e3_skalowalnosc](../e3_skalowalnosc/README.md)). O porażce ewolucji decyduje więc nie sama wielkość sieci, ale też **trudność zadania**.
- **Rodzaj ewolucji ma duże znaczenie.** Strategia ewolucyjna była lepsza od algorytmu genetycznego o 10 punktów, też w każdym powtórzeniu.
- Rodzaj gradientu ma dużo mniejsze: Adam jest lepszy od SGD tylko o 1 punkt (p = 0,045 w ostrożniejszym teście).
- Największa różnica jest w szybkości. Gradient dochodzi do 70% już przy pierwszym próbnym egzaminie, a obie ewolucje uczą się aż do końca budżetu i 70% nie osiągają.
- Adam szybko się przeucza: bez walidacji na końcu miałby 73,6%. Przy ewolucjach w tym budżecie przeuczenia nie widać.
- Wszystkie metody mają kłopot z tym samym: najtrudniejszy jest pies, potem kot, i często są mylone ze sobą.

## Na co uważać

- Ewolucje nie skończyły się uczyć, więc większy budżet zmniejszyłby różnicę. Nie wiadomo, czy do zera.
- Najlepszy moment Adama mógł wypaść jeszcze przed 50. ewaluacją, a wybrany krok (0,01) jest największy ze sprawdzanych. Jego wynik może być więc trochę zaniżony, co nie zmienia zwycięzcy.
- Regresja logistyczna, czyli model bez warstw ukrytych, ma średnio 72,1% (3 podziały). Oba gradienty są trochę powyżej, a obie ewolucje poniżej.
- W zbiorze są rysunki niedokończone i nie na temat, więc 100% jest nieosiągalne.
- Strojono po jednym ustawieniu na metodę. Szum strategii ewolucyjnej i wielkość populacji były stałe.
- Strojenie i porównanie dzielą te same rysunki, tylko inaczej wylosowane. Dotyczy to wszystkich metod tak samo.
- Ewaluacja gradientu to przejście w przód i wstecz, a ewolucji tylko w przód. Dlatego obok jest też czas.

## Skąd są dane

[Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), Google, licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Użyto pierwszych 1000 rysunków z każdego pliku. Program pobiera je sam przy pierwszym uruchomieniu (ok. 8 MB) i sprawdza, czy są identyczne.

## Jak powtórzyć

Trwa ok. 55 minut (na Ryzen 5 9600X).

```
uv run python run.py e4_bazgroly
```
