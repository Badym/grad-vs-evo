# NEAT: sieć, która sama się buduje

## Pytanie

Czy ewolucja, która zmienia też budowę sieci, znajdzie mniejszą sieć niż ta dobrana ręcznie? Czy taka sieć będzie równie trafna?

## Ustawienia

| | |
|---|---|
| Zadania | XOR, parzystość, dwa księżyce, Iris, Wine, Breast Cancer |
| Metoda | NEAT napisany od zera według pracy Stanleya i Miikkulainena (2002) |
| Start | wejścia połączone wprost z wyjściami, bez neuronów ukrytych |
| Mutacja | zmienia wagi, a czasem dokłada neuron (3% dzieci) albo połączenie (5%) |
| Populacja | 50 sieci podzielonych na gatunki |
| Strojenie | 5 wartości siły mutacji, 3 osobne ziarna, wybór według walidacji |
| Budżet, podziały danych, powtórzenia | takie same jak w porównaniach z E1 i E2 |

Wyniki pozostałych metod pochodzą z gotowych porównań. Porównujemy je z NEAT na tych samych podziałach danych. Wielkość sieci to liczba działających połączeń razem z biasami. Liczą się tylko te, które mają wpływ na odpowiedź. Pełne ustawienia: [config.yaml](config.yaml), przebieg strojenia: [strojenie.csv](strojenie.csv).

## Wynik

![Wielkość sieci](rozmiar.png)

![Trafność](trafnosc.png)

![Znalezione sieci](sieci.png)

| Zadanie | Sieć ręczna (wagi) | NEAT na starcie (wagi) | NEAT na końcu (wagi, mediana) | Wynik NEAT | Wynik gradientu (Adam) |
|---|---|---|---|---|---|
| XOR | 17 | 3 | 15 | rozwiązane 20/20 | rozwiązane 19/20 |
| Parzystość | 71 | 6 | 13 | **rozwiązane 0/20** | rozwiązane 20/20 |
| Dwa księżyce | 33 | 3 | 13,5 | 95,6% | 96,3% |
| Iris | 67 | 15 | 19 | 94,9% | 94,3% |
| Wine | 139 | 42 | 42,5 | 96,1% | 97,6% |
| Breast Cancer | 266 | 62 | 62 | 97,1% | 97,6% |

Procenty to średnia trafność na teście. Pełne tabele: [podsumowanie.csv](podsumowanie.csv), wielkość sieci w każdym powtórzeniu: [rozmiary.csv](rozmiary.csv), testy statystyczne: [statystyka.csv](statystyka.csv).

## Wniosek

- **Na czterech zadaniach z sześciu NEAT ma od 2 do 4 razy mniejszą sieć i podobną trafność.** To dwa księżyce, Iris, Wine i Breast Cancer. Ostrożniejszy test nie potwierdza żadnej różnicy w trafności.
- **Na XOR sieć wychodzi podobnej wielkości** jak ręczna (15 i 17 wag).
- **Parzystości NEAT nie rozwiązał ani razu.** Ma tam średnio 55% trafności, czyli prawie zgaduje, a oba gradienty rozwiązują ją zawsze. Małej sieci nie można tu uznać za sukces.
- Hipoteza H4 (NEAT znajduje mniejsze sieci) potwierdza się więc **częściowo**: na łatwych zadaniach tak, na trudniejszym nie.

## Na co uważać

- **Na Wine i Breast Cancer NEAT prawie nic nie zbudował.** Skończył z siecią tej samej wielkości, z jaką zaczął. Mała sieć wynika tam z małego startu, a nie z długich poszukiwań.
- Te zbiory nie potrzebują warstwy ukrytej: regresja logistyczna ma na nich podobną trafność. Człowiek też mógłby więc wybrać mniejszą sieć. Prawdziwe budowanie widać na XOR i dwóch księżycach, gdzie bez neuronów ukrytych się nie da.
- Na Wine zwykły test Wilcoxona wskazuje na przewagę obu gradientów nad NEAT (p = 0,04 i 0,02). Ostrożniejszy test tego nie potwierdza.
- Autorzy NEAT używali 150 sieci w populacji, tu jest 50, tak jak w pozostałych metodach. Krótka próba ze 150 sieciami wypadła gorzej, bo przy tym samym budżecie jest wtedy 3 razy mniej pokoleń.
- Strojono tylko siłę mutacji. Szanse na nowy neuron i nowe połączenie są wzięte z pracy autorów, więc parzystość mogłaby pójść lepiej przy innych.
- Dla XOR i Iris wygrała największa sprawdzana siła mutacji, więc jeszcze większa mogłaby być lepsza.
- Uproszczenie: sieci nie krzyżują się między gatunkami. W pracy autorów zdarza się to raz na tysiąc dzieci.
- NEAT buduje własną sieć, więc nie wchodzi do [zbiorczego wyniku](../zbiorczy_wynik/README.md), gdzie wszystkie metody uczą tę samą.

## Jak powtórzyć

Najpierw muszą być gotowe porównania z E1 i E2. Trwa ok. 1,5 minuty (na Ryzen 5 9600X).

```
uv run python run.py e2_neat
```
