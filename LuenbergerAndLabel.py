import pandas as pd

def Luenberger(df):
    USRC = df["USRC"]
    Y_C1 = df["Y_C1"]
    Y_rf = df["Y_rf"]
    Y_C2 = df["Y_C2"]
    USRC = USRC / 819
    Y_C1 = Y_C1 / 819
    Y_rf = Y_rf / 819
    Y_C2 = Y_C2 / 819
    Cer0 = [0]
    Cer1 = [0]
    Cres = [0]
    Z0 = [0]
    Z1 = [0]
    Y_est = [0]
    A = [[0.9999995, 0.00199700266], [-0.000499250666, 0.997003997]]
    B = [[0.000000499500333], [0.000499250666]]
    C = [[1, 0]]
    D = [[0]]
    G = [[0.198382342893521], [1.43040258523827]]
    for i in range(len(USRC) - 1):
        Cer0.append(A[0][0] * Cer0[i] + A[0][1] * Cer1[i] - G[0][0] * Cres[i])
        Cer1.append(A[1][0] * Cer0[i] + A[1][1] * Cer1[i] - G[1][0] * Cres[i])
        Z0.append(A[0][0] * Z0[i] + A[0][1] * Z1[i] + B[0][0] * USRC[i] + G[0][0] * Cres[i])
        Z1.append(A[1][0] * Z0[i] + A[1][1] * Z1[i] + B[1][0] * USRC[i] + G[1][0] * Cres[i])
        Y_est.append(C[0][0] * Z0[i + 1] + C[0][1] * Z1[i + 1] + D[0][0] * USRC[i + 1])
        Cres.append(Y_C2[i + 1] - Y_est[i + 1])
    return Cer0, Cer1, Cres




dfH = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCHealthy.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfH)
dfH["Cer0"] = Cer0
dfH["Cer1"] = Cer1
dfH["Cres"] = Cres
dfH["Health_label"] = "Healthy"

dfR10 = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR1Null.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR10)
dfR10["Cer0"] = Cer0
dfR10["Cer1"] = Cer1
dfR10["Cres"] = Cres
dfR10["Health_label"] = "R1Null"

dfR1L = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR1Low.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR1L)
dfR1L["Cer0"] = Cer0
dfR1L["Cer1"] = Cer1
dfR1L["Cres"] = Cres
dfR1L["Health_label"] = "R1Low"

dfR1H = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR1High.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR1H)
dfR1H["Cer0"] = Cer0
dfR1H["Cer1"] = Cer1
dfR1H["Cres"] = Cres
dfR1H["Health_label"] = "R1High"

dfR1I = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR1Inf.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR1I)
dfR1I["Cer0"] = Cer0
dfR1I["Cer1"] = Cer1
dfR1I["Cres"] = Cres
dfR1I["Health_label"] = "R1Inf"

dfR20 = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR2Null.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR20)
dfR20["Cer0"] = Cer0
dfR20["Cer1"] = Cer1
dfR20["Cres"] = Cres
dfR20["Health_label"] = "R2Null"

dfR2L = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR2Low.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR2L)
dfR2L["Cer0"] = Cer0
dfR2L["Cer1"] = Cer1
dfR2L["Cres"] = Cres
dfR2L["Health_label"] = "R2Low"

dfR2H = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR2High.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR2H)
dfR2H["Cer0"] = Cer0
dfR2H["Cer1"] = Cer1
dfR2H["Cres"] = Cres
dfR2H["Health_label"] = "R2High"

dfR2I = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCR2Inf.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfR2I)
dfR2I["Cer0"] = Cer0
dfR2I["Cer1"] = Cer1
dfR2I["Cres"] = Cres
dfR2I["Health_label"] = "R2Inf"

dfC10 = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC1Null.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC10)
dfC10["Cer0"] = Cer0
dfC10["Cer1"] = Cer1
dfC10["Cres"] = Cres
dfC10["Health_label"] = "C1Null"

dfC1L = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC1Low.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC1L)
dfC1L["Cer0"] = Cer0
dfC1L["Cer1"] = Cer1
dfC1L["Cres"] = Cres
dfC1L["Health_label"] = "C1Low"

dfC1H = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC1High.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC1H)
dfC1H["Cer0"] = Cer0
dfC1H["Cer1"] = Cer1
dfC1H["Cres"] = Cres
dfC1H["Health_label"] = "C1High"

dfC1I = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC1Inf.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC1I)
dfC1I["Cer0"] = Cer0
dfC1I["Cer1"] = Cer1
dfC1I["Cres"] = Cres
dfC1I["Health_label"] = "C1Inf"

dfC20 = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC2Null.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC20)
dfC20["Cer0"] = Cer0
dfC20["Cer1"] = Cer1
dfC20["Cres"] = Cres
dfC20["Health_label"] = "C2Null"

dfC2L = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC2Low.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC2L)
dfC2L["Cer0"] = Cer0
dfC2L["Cer1"] = Cer1
dfC2L["Cres"] = Cres
dfC2L["Health_label"] = "C2Low"

dfC2H = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC2High.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC2H)
dfC2H["Cer0"] = Cer0
dfC2H["Cer1"] = Cer1
dfC2H["Cres"] = Cres
dfC2H["Health_label"] = "C2High"

dfC2I = pd.read_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRCC2Inf.txt", sep=r"\s+")
Cer0, Cer1, Cres = Luenberger(dfC2I)
dfC2I["Cer0"] = Cer0
dfC2I["Cer1"] = Cer1
dfC2I["Cres"] = Cres
dfC2I["Health_label"] = "C2Inf"






df = pd.concat([dfH, dfR10, dfR1L, dfR1H, dfR1I, dfR20, dfR2L, dfR2H, dfR2I, dfC10, dfC1L, dfC1H, dfC1I, dfC20, dfC2L, dfC2H, dfC2I], ignore_index=True)

df.to_csv(r"C:\Users\thijs\Documents\Stage\RCRC_Datasets\RCRC_Dataset.csv", sep=" ", index=False)