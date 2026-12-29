#include "TClass.h"
#include "TDataMember.h"
#include "TPythia8.h"
#include "TPythia8Decayer.h"
#include "Pythia8/Pythia.h"
#include "G4ParticleTable.hh"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
const std::vector<int>& Py8ToSkip() {
  // Particles to skip. These are not in the default Geant4 table.
  static const std::vector<int> to_skip = {413, 415, 423, 425, 433, 435, 440, 445, 513, 515,
  523, 525, 533, 535, 543, 545, 551, 555, 4114, 4214, 4224, 4324, 4314, 4334,
  4414, 4424, 4434, 4312, 4322, 4412, 4422, 4432, 4444, 5114, 5214, 5224, 5312,
  5322, 5314, 5324, 5334, 5412, 5422, 5414, 5424, 5432, 5434, 5444, 5514, 5524,
  5534, 5544, 5142, 5242, 5342, 5442, 5512, 5522, 5532, 5542, 5554};
  return to_skip;
}

void ForcePythia8CharmMuonic(TPythia8Decayer* decayer) {
  // TPythia8::Instance() allocates a separate instance from TPythia8Decayer::fPythia8;
  // configure the decayer's own fPythia8 instance before decayer->Init().
  TClass* cls = TClass::GetClass("TPythia8Decayer");
  TDataMember* dm = cls ? cls->GetDataMember("fPythia8") : nullptr;
  TPythia8* tp8 = dm ? *reinterpret_cast<TPythia8**>(reinterpret_cast<char*>(decayer) + dm->GetOffset()) : nullptr;
  Pythia8::Pythia* p8 = tp8 ? tp8->Pythia8() : nullptr;
  if (!p8) {
    std::cerr << "FATAL: null TPythia8Decayer::fPythia8" << std::endl;
    return;
  }
  const int charm_pdgs[] = {411, 421, 431, 4122, 4132, 4232, 4332};
  for (int pid : charm_pdgs) {
    p8->readString(Form("%d:onMode = off", pid));
    p8->readString(Form("%d:onIfAny = 13 -13", pid));
  }
  std::cout << "DecayConfigPy8_CharmMu: forced direct +-13 decays on 7 charm species (+antiparticles)" << std::endl;
}
}

void DecayConfigPythia8(){
  // Decay heavy hadrons and taus with Pythia8 (forced muonic channels for charm signals)
  const auto& to_skip = Py8ToSkip();
  TDatabasePDG *db = TDatabasePDG::Instance();

  TPythia8Decayer* decayer = new TPythia8Decayer();
  ForcePythia8CharmMuonic(decayer);
  decayer->Init();

  TVirtualMC::GetMC()->SetExternalDecayer(decayer);

  G4ParticleTable* particleTable = G4ParticleTable::GetParticleTable();
  std::string g4cmd = "/mcPhysics/setExtDecayerSelection";

  std::cout << "DecayConfigPy8 macro: setting heavy flavour decays via Pythia8" << std::endl;
  for (TObject * obj : *(db->ParticleList())) {
    TParticlePDG * p = dynamic_cast<TParticlePDG*>(obj);
    if (!p) {
      std::cout << "DecayConfigPy8 WARNING: got object other than TParticlePDG from particle list" << std::endl;
      continue;
    }

    bool isCharm = (strcmp("CharmedMeson", p->ParticleClass()) == 0) ||
      (strcmp("CharmedBaryon", p->ParticleClass()) == 0) ||
      p->Charm();
    bool isBeauty = (strcmp("B-Meson", p->ParticleClass()) == 0) ||
      (strcmp("B-Baryon", p->ParticleClass()) == 0) ||
      p->Beauty();

    if (isCharm || isBeauty){
      if (std::find(to_skip.begin(), to_skip.end(), abs(p->PdgCode())) != to_skip.end()){
        continue;
      }
      G4ParticleDefinition* g4p = particleTable->FindParticle(p->PdgCode());
      if (!g4p) continue;
      std::string g4name = g4p->GetParticleName();
      if (g4name.find("omega") != std::string::npos || g4name.find("lambda") != std::string::npos) {
        continue;
      }
      g4cmd += " ";
      g4cmd += g4name;
    }
  }

  std::cout << "DecayConfigPy8 macro: setting other decays (short-lived and tau) via Pythia8" << std::endl;
  std::vector<int> pdgs_to_decay_with_pythia8 = {
    221, // eta
    331, // eta_prime
    15,  // tau
    -15  // tau bar
  };

  for (int pdg : pdgs_to_decay_with_pythia8){
    G4ParticleDefinition* g4p = particleTable->FindParticle(pdg);
    g4cmd += " ";
    g4cmd += g4p ? std::string(g4p->GetParticleName()) : std::string(db->GetParticle(pdg)->GetName());
  }
  dynamic_cast<TGeant4*>(TVirtualMC::GetMC())->ProcessGeantCommand(g4cmd.c_str());
}

void DecayConfigPy8_PostInit(){
  G4ParticleTable* particleTable = G4ParticleTable::GetParticleTable();
  const int exact_pdgs[] = {
    4122, -4122, // lambda_c+, anti_lambda_c+
    4132, -4132, // xi_c0, anti_xi_c0
    4232, -4232, // xi_c+, anti_xi_c+
    4332, -4332, // omega_c0, anti_omega_c0
    5122, -5122, // lambda_b, anti_lambda_b
    5332, -5332  // omega_b-, anti_omega_b-
  };
  for (int pdg : exact_pdgs) {
    if (G4ParticleDefinition* g4p = particleTable->FindParticle(pdg)) {
      g4p->SetDecayTable(0);
    }
  }
}

void DecayConfig() { DecayConfigPythia8(); }
