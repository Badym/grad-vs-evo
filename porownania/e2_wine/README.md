# E2: Wine

## Pytanie

Czy ewolucja nadal dorównuje gradientowi, gdy cech jest więcej (13 zamiast 4)?

## Ustawienia

| | |
|---|---|
| Dane | 178 win, 13 pomiarów chemicznych, 3 odmiany winogron (59, 71 i 48 sztuk) |
| Podział | 106 do nauki, 36 do walidacji, 36 do testu |
| Sieć | 13 wejść, 8 neuronów ukrytych (tanh), 3 wyjścia = 139 wag |
| Metody | Adam; algorytm genetyczny (populacja 50, elita 2, turniej 3) |
| Budżet | 5000 ewaluacji na metodę |
| Powtórzenia | 30, każde z innym podziałem danych; w danym powtórzeniu obie metody dostają ten sam podział |

Co 50 ewaluacji sieć zdaje próbny egzamin na danych walidacyjnych. Do testu idzie sieć z najmniejszym błędem na tym egzaminie. Pełne ustawienia: [config.yaml](config.yaml).

## Wynik

![Trafność na danych testowych](trafnosc.png)

![Błąd na danych walidacyjnych](walidacja.png)

![Pomyłki](pomylki.png)

![Błąd na danych uczących](blad.png)

| | Gradient (Adam) | Ewolucja (GA) |
|---|---|---|
| Trafność na teście (średnia) | 97,6% | 94,8% |
| Trafność na teście (najgorsze powtórzenie) | 88,9% | 86,1% |
| Lepsza w tylu powtórzeniach (remis: 6) | 18 | 6 |
| Ewaluacje do 90% (mediana) | do 50 | 800 |
| Najlepszy próbny egzamin (mediana ewaluacji) | 750 | 2800 |
| Czas całego budżetu (mediana) | ok. 1,3 s | ok. 0,05 s |

Testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- Gradient miał średnio o 2,8 punktu procentowego lepszą trafność i był lepszy 3 razy częściej.
- Nie jest to jeszcze pewne: test Wilcoxona wskazuje różnicę (p = 0,001), ale ostrożniejszy test t, który uwzględnia wspólne dane, już nie (p = 0,27).
- Problemem ewolucji nie jest zbyt mały budżet. Na danych do nauki obie metody dochodzą do 100%, ale rozwiązanie znalezione przez ewolucję gorzej działa na nowych winach.
- Możliwy powód, jeszcze niesprawdzony: wagi sieci z ewolucji są ok. 4 razy większe (zmierzone na 8 powtórzeniach), bo każda mutacja dokłada losową zmianę, także do niepotrzebnych wag.

## Na co uważać

- Ustawienia metod nie były strojone. Dla ewolucji ważna może być siła mutacji.
- Test ma tylko 36 win, a wszystkie powtórzenia korzystają z tych samych 178.
- Regresja logistyczna, czyli model bez warstwy ukrytej, ma na tych samych podziałach średnio 97,5%. Zadanie nie wymaga więc sieci z warstwą ukrytą.

## Jak powtórzyć

```
uv run python run.py e2_wine
```
