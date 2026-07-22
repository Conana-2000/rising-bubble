/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2022-2023 OpenFOAM Foundation
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "incompressibleVoF.H"
#include "localEulerDdtScheme.H"
#include "fvCorrectPhi.H"
#include "geometricZeroField.H"
#include "addToRunTimeSelectionTable.H"
#include "fvmDiv.H"
#include "fvcSnGrad.H"
#include "fvcReconstruct.H"
#include "fvcFlux.H"

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{
namespace solvers
{
    defineTypeNameAndDebug(incompressibleVoFInterfaceBias, 0);
    addToRunTimeSelectionTable(solver, incompressibleVoFInterfaceBias, fvMesh);
}
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::solvers::incompressibleVoFInterfaceBias::incompressibleVoFInterfaceBias
(
    fvMesh& mesh
)
:
    twoPhaseVoFSolver
    (
        mesh,
        autoPtr<twoPhaseVoFMixture>(new incompressibleTwoPhaseVoFMixture(mesh))
    ),

    mixture
    (
        refCast<incompressibleTwoPhaseVoFMixture>(twoPhaseVoFSolver::mixture)
    ),

    p
    (
        IOobject
        (
            "p",
            runTime.name(),
            mesh,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        p_rgh + rho*buoyancy.gh
    ),

    pressureReference_
    (
        p,
        p_rgh,
        pimple.dict()
    ),

    momentumTransport
    (
        U,
        phi,
        alphaPhi1,
        mixture
    )
{
    // Read the controls
    readControls();

    if (correctPhi || mesh.topoChanging())
    {
        rAU = new volScalarField
        (
            IOobject
            (
                "rAU",
                runTime.name(),
                mesh,
                IOobject::READ_IF_PRESENT,
                IOobject::AUTO_WRITE
            ),
            mesh,
            dimensionedScalar(dimTime/dimDensity, 1)
        );
    }

    if (!runTime.restart() || !divergent())
    {
        correctUphiBCs(U_, phi_, true);

        fv::correctPhi
        (
            phi_,
            U,
            p_rgh,
            rAU,
            autoPtr<volScalarField>(),
            pressureReference(),
            pimple
        );
    }
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

Foam::solvers::incompressibleVoFInterfaceBias::~incompressibleVoFInterfaceBias()
{}


// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * * //

Foam::tmp<Foam::surfaceScalarField>
Foam::solvers::incompressibleVoFInterfaceBias::alphaPhi
(
    const surfaceScalarField& phi,
    const volScalarField& alpha,
    const dictionary& alphaControls
)
{
    const scalar epsilon
    (
        alphaControls.lookupOrDefault<scalar>("interfaceBiasEpsilon", 0)
    );

    const scalar referenceVelocity
    (
        alphaControls.lookupOrDefault<scalar>
        (
            "interfaceBiasReferenceVelocity",
            0.24
        )
    );

    if (mag(epsilon) <= small || mag(referenceVelocity) <= small)
    {
        return twoPhaseSolver::alphaPhi(phi, alpha, alphaControls);
    }

    const surfaceScalarField alphaFace(fvc::interpolate(alpha));

    const surfaceScalarField interfaceWeight
    (
        "interfaceBiasWeight",
        4.0*alphaFace*(1.0 - alphaFace)
    );

    const dimensionedVector biasVelocity
    (
        "interfaceBiasVelocity",
        dimVelocity,
        vector(0, epsilon*referenceVelocity, 0)
    );

    const surfaceScalarField phiInterfaceBias
    (
        "phiInterfaceBias",
        phi + interfaceWeight*(mesh.Sf() & biasVelocity)
    );

    return twoPhaseSolver::alphaPhi(phiInterfaceBias, alpha, alphaControls);
}


void Foam::solvers::incompressibleVoFInterfaceBias::prePredictor()
{
    twoPhaseVoFSolver::prePredictor();

    const dimensionedScalar& rho1 = mixture.rho1();
    const dimensionedScalar& rho2 = mixture.rho2();

    // Calculate the mass-flux from the accumulated alphaPhi1
    rhoPhi = (alphaPhi1*(rho1 - rho2) + phi*rho2);

    if (pimple.predictTransport())
    {
        momentumTransport.predict();
    }
}


void Foam::solvers::incompressibleVoFInterfaceBias::momentumPredictor()
{
    volVectorField& U = U_;

    tUEqn =
    (
        fvm::ddt(rho, U) + fvm::div(rhoPhi, U)
      + MRF.DDt(rho, U)
      + divDevTau(U)
     ==
        fvModels().source(rho, U)
    );
    fvVectorMatrix& UEqn = tUEqn.ref();

    UEqn.relax();

    fvConstraints().constrain(UEqn);

    if (pimple.momentumPredictor())
    {
        const scalar acceleration
        (
            mesh.solution().solverDict(U.name()).lookupOrDefault<scalar>
            (
                "interfaceMomentumBiasAcceleration",
                0
            )
        );

        tmp<volVectorField> tInterfaceMomentumBias;

        if (mag(acceleration) > small)
        {
            const word biasRegion
            (
                mesh.solution().solverDict(U.name()).lookupOrDefault<word>
                (
                    "interfaceMomentumBiasRegion",
                    "interface"
                )
            );

            tmp<volScalarField> tbiasWeight;

            if (biasRegion == "bubble")
            {
                tbiasWeight = volScalarField::New
                (
                    "interfaceMomentumBiasWeight",
                    alpha2
                );
            }
            else if (biasRegion == "interface")
            {
                tbiasWeight = volScalarField::New
                (
                    "interfaceMomentumBiasWeight",
                    4.0*alpha1*(1.0 - alpha1)
                );
            }
            else
            {
                FatalErrorInFunction
                    << "Unknown interfaceMomentumBiasRegion " << biasRegion
                    << ". Valid choices are interface and bubble."
                    << exit(FatalError);
            }

            const volScalarField& biasWeight = tbiasWeight();

            const dimensionedVector biasAcceleration
            (
                "interfaceMomentumBiasAcceleration",
                dimAcceleration,
                vector(0, acceleration, 0)
            );


            tInterfaceMomentumBias = volVectorField::New
            (
                "interfaceMomentumBias",
                rho*biasWeight*biasAcceleration
            );
        }
        else
        {
            tInterfaceMomentumBias = volVectorField::New
            (
                "interfaceMomentumBias",
                mesh,
                dimensionedVector(dimForce/dimVolume, Zero)
            );
        }

        solve
        (
            UEqn
         ==
            fvc::reconstruct
            (
                (
                    surfaceTensionForce()
                  - buoyancy.ghf*fvc::snGrad(rho)
                  - fvc::snGrad(p_rgh)
                ) * mesh.magSf()
            )
          + tInterfaceMomentumBias()
        );

        fvConstraints().constrain(U);
    }
}


void Foam::solvers::incompressibleVoFInterfaceBias::pressureCorrector()
{
    incompressiblePressureCorrector(p);
}


void Foam::solvers::incompressibleVoFInterfaceBias::thermophysicalPredictor()
{}


void Foam::solvers::incompressibleVoFInterfaceBias::postCorrector()
{
    if (pimple.correctTransport())
    {
        momentumTransport.correct();
    }

    const dictionary& USolverDict = mesh.solution().solverDict(U_.name());

    const scalar contaminationDeltaU
    (
        USolverDict.lookupOrDefault<scalar>
        (
            "bubbleVelocityContaminationDeltaU",
            0
        )
    );

    const scalar contaminationStartTime
    (
        USolverDict.lookupOrDefault<scalar>
        (
            "bubbleVelocityContaminationStartTime",
            great
        )
    );

    if
    (
        mag(contaminationDeltaU) > small
     && runTime.value() + small >= contaminationStartTime
    )
    {
        const dimensionedVector contaminationVelocity
        (
            "bubbleVelocityContamination",
            dimVelocity,
            vector(0, contaminationDeltaU, 0)
        );

        U_ += alpha2*contaminationVelocity;
        U_.correctBoundaryConditions();

        // Carry the contaminated velocity into the next alpha-transport step.
        phi_ = fvc::flux(U_);
    }
}


// ************************************************************************* //
