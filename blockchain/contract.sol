
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract FakeNewsEvidence {

    address public owner;

    mapping(address => bool) public authorizedRecorders;
    mapping(bytes32 => bytes32) private hashPrediction;
    mapping(bytes32 => bool) private evidenceExists;

    event EvidenceStored(
        bytes32 indexed newsHash,
        bytes32 prediction,
        address indexed recorder
    );

    event RecorderAuthorized(address indexed recorder);
    event RecorderRevoked(address indexed recorder);

    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner can perform this action");
        _;
    }

    modifier onlyAuthorizedRecorder() {
        require(
            authorizedRecorders[msg.sender],
            "Unauthorized recorder"
        );
        _;
    }

    constructor() {
        owner = msg.sender;
        authorizedRecorders[msg.sender] = true;
        emit RecorderAuthorized(msg.sender);
    }

    function authorizeRecorder(address recorder) external onlyOwner {
        require(recorder != address(0), "Invalid recorder address");
        require(!authorizedRecorders[recorder], "Already authorized");

        authorizedRecorders[recorder] = true;
        emit RecorderAuthorized(recorder);
    }

    function revokeRecorder(address recorder) external onlyOwner {
        require(authorizedRecorders[recorder], "Recorder not authorized");

        authorizedRecorders[recorder] = false;
        emit RecorderRevoked(recorder);
    }

    function storeEvidence(
        bytes32 _newsHash,
        bytes32 _prediction
    ) external onlyAuthorizedRecorder {

        require(_newsHash != bytes32(0), "Empty news hash");
        require(_prediction != bytes32(0), "Empty prediction hash");
        require(!evidenceExists[_newsHash], "Hash already exists");

        hashPrediction[_newsHash] = _prediction;
        evidenceExists[_newsHash] = true;

        emit EvidenceStored(
            _newsHash,
            _prediction,
            msg.sender
        );
    }

    function verifyHash(bytes32 _newsHash)
        external
        view
        returns (bool)
    {
        return evidenceExists[_newsHash];
    }

    function getPrediction(bytes32 _newsHash)
        external
        view
        returns (bytes32)
    {
        require(evidenceExists[_newsHash], "Evidence not found");

        return hashPrediction[_newsHash];
    }
}
